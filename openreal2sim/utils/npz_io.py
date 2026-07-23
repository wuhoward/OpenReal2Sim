#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
openreal2sim/utils/npz_io.py
============================
Utilities for loading scene data from .npz input files and wiring them
into the pipeline without copying large arrays into scene.pkl.

Design
------
The .npz file is the **primary input** for a scene (images, mask, and
optionally camera parameters).  scene.pkl is the **accumulated computed
output** (depths, intrinsics, extrinsics, inpainting results, …).

Images are intentionally NOT stored in scene.pkl — they live in the .npz
file and are loaded on demand via ``load_images_from_scene()``.

To make this transparent to callers that do::

    images = scene_data["images"]

the scene dict always contains a special key ``"input_npz"`` pointing at
the source .npz file.  ``load_images_from_scene()`` checks that key as a
fallback when ``"images"`` is absent from the dict.

Public API
----------
setup_keys_from_npz_args(input_npz, input_dir, output_dir, gpu, repo_root)
    → (keys: list[str], cfg: dict)

    Main entry point for CLI scripts.  Resolves scene names, creates output
    directories and repo symlinks, writes a minimal scene.pkl containing
    ``{input_npz, mask}`` for each scene, then returns the key list and an
    in-memory config dict.

load_images_from_scene(scene_data) → np.ndarray [N, H, W, 3]
    Load images from scene.pkl (if stored) or from the NPZ path recorded in
    ``scene_data["input_npz"]``.  Raises KeyError if neither source works.

load_mask_from_scene(scene_data) → dict | None
    Load mask from scene.pkl or the NPZ.

scan_input_dir(input_dir) → list[Path]
    Return a sorted list of *.npz paths found in a directory.

make_minimal_cfg(keys, gpu) → dict
    Return an in-memory config dict (same shape as config.yaml).
"""

import pickle
from pathlib import Path
from typing import Optional
import sys
import contextlib

import numpy as np

@contextlib.contextmanager
def _numpy_2_to_1_compat():
    """Temporarily alias numpy.core to numpy._core for loading NPZ files saved by numpy 2.x."""
    added_core = False
    added_multi = False
    if "numpy._core" not in sys.modules and "numpy.core" in sys.modules:
        sys.modules["numpy._core"] = sys.modules["numpy.core"]
        added_core = True
    if "numpy._core.multiarray" not in sys.modules and "numpy.core.multiarray" in sys.modules:
        sys.modules["numpy._core.multiarray"] = sys.modules["numpy.core.multiarray"]
        added_multi = True
    
    try:
        yield
    finally:
        if added_core:
            del sys.modules["numpy._core"]
        if added_multi:
            del sys.modules["numpy._core.multiarray"]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _repo_root_from_this_file() -> Path:
    """openreal2sim/utils/npz_io.py  →  repo root (two levels up)."""
    return Path(__file__).resolve().parents[2]


def _ensure_symlink(link_path: Path, target: Path) -> None:
    """Create (or refresh) a symlink at link_path → target."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return  # already correct
        link_path.unlink()
    elif link_path.exists():
        print(f"[npz_io] Warning: {link_path} is a real directory; skipping symlink.")
        return
    link_path.symlink_to(target.resolve())
    print(f"[npz_io] Symlink: {link_path} -> {target.resolve()}")


def _load_npz(npz_path: Path) -> dict:
    """Load all keys from the NPZ file into a plain dict, unwrapping 0-d
    object arrays (e.g. dicts saved as object scalars)."""
    with _numpy_2_to_1_compat():
        z = np.load(npz_path, allow_pickle=True)
        data = {}
        for key in z.keys():
            val = z[key]
            if val.dtype == object and val.shape == ():
                val = val.item()
            data[key] = val
    return data


# ---------------------------------------------------------------------------
# Public helpers — image / mask loading
# ---------------------------------------------------------------------------

def load_images_from_scene(scene_data: dict) -> np.ndarray:
    """Return the [N, H, W, 3] uint8 image array for this scene.

    Tries in order:
    1. ``scene_data["images"]``  — if images were previously cached in pkl
    2. ``scene_data["input_npz"]`` — load from the original NPZ file

    Raises
    ------
    KeyError
        If neither source is available.
    """
    if "images" in scene_data:
        return scene_data["images"]

    npz_path = scene_data.get("input_npz")
    if npz_path is None:
        raise KeyError(
            "'images' not found in scene dict and no 'input_npz' path is stored. "
            "Was setup_keys_from_npz_args() called before the pipeline?"
        )

    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"[npz_io] input_npz not found on disk: {npz_path}")

    with _numpy_2_to_1_compat():
        z = np.load(npz_path, allow_pickle=True)
        if "images" not in z:
            raise KeyError(
                f"'images' key not found in NPZ file: {npz_path}\n"
                "Please make sure the NPZ file contains the 'images' array [N, H, W, 3]."
            )

        images = z["images"]
        if images.dtype == object and images.shape == ():
            images = images.item()
    print(f"[npz_io] Loaded images from NPZ: {npz_path}  shape={images.shape}")
    return images


def load_mask_from_scene(scene_data: dict):
    """Return the mask dict for this scene, or None if unavailable.

    Tries ``scene_data["mask"]`` first, then the source NPZ.
    """
    if "mask" in scene_data:
        return scene_data["mask"]

    npz_path = scene_data.get("input_npz")
    if npz_path is None:
        return None

    npz_path = Path(npz_path)
    if not npz_path.is_file():
        return None

    with _numpy_2_to_1_compat():
        z = np.load(npz_path, allow_pickle=True)
        if "mask" not in z:
            return None

        mask = z["mask"]
        if mask.dtype == object and mask.shape == ():
            mask = mask.item()
    return mask


# ---------------------------------------------------------------------------
# Scene directory / pkl initialisation
# ---------------------------------------------------------------------------

def _init_scene_pkl(
    npz_path: Path,
    scene_output_dir: Path,
) -> Path:
    """Write a minimal scene.pkl containing ``input_npz`` and ``mask``.

    - Images are intentionally NOT loaded here; scripts use
      ``load_images_from_scene()`` to fetch them on demand from the NPZ.
    - The ``mask`` dict is small and used by many scripts, so it is stored.
    - If a scene.pkl already exists, only missing keys are added (existing
      computed data such as depths/intrinsics is preserved).
    """
    scene_pkl_path = scene_output_dir / "scene" / "scene.pkl"
    scene_pkl_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing pkl if present
    if scene_pkl_path.exists():
        with open(scene_pkl_path, "rb") as fh:
            scene_data = pickle.load(fh)
        print(
            f"[npz_io] Existing scene.pkl found "
            f"(keys: {list(scene_data.keys())})"
        )
    else:
        scene_data = {}

    # Always update the input_npz path (in case it moved)
    scene_data["input_npz"] = str(npz_path.resolve())

    # Load mask from NPZ into scene.pkl (it's small and widely needed)
    if "mask" not in scene_data:
        npz_data = _load_npz(npz_path)
        if "mask" in npz_data:
            scene_data["mask"] = npz_data["mask"]
            print(f"[npz_io] Stored mask in scene.pkl "
                  f"(frames: {list(npz_data['mask'].keys())[:5]})")
        else:
            print("[npz_io] Warning: 'mask' key not found in NPZ.")
    else:
        print("[npz_io] mask already in scene.pkl — keeping existing.")

    with open(scene_pkl_path, "wb") as fh:
        pickle.dump(scene_data, fh)
    print(f"[npz_io] scene.pkl → {scene_pkl_path}")
    return scene_pkl_path


# ---------------------------------------------------------------------------
# Main public entry point
# ---------------------------------------------------------------------------

def setup_keys_from_npz_args(
    input_npz=None,
    input_dir=None,
    output_dir=None,
    gpu: str = "0",
    repo_root=None,
) -> tuple:
    """Resolve NPZ scenes, create output dirs, initialise scene.pkl files.

    Parameters
    ----------
    input_npz:
        Path to a single .npz scene file.  Mutually exclusive with
        *input_dir*.
    input_dir:
        Directory containing one .npz per scene.  All scenes are
        processed.
    output_dir:
        External root directory for per-scene outputs.  When provided,
        per-scene folders are created here and the repo's
        ``outputs/{scene_name}`` symlinks to them so pipeline scripts
        work without path changes.  If *None*, the default
        ``{repo_root}/outputs/`` is used.
    gpu:
        GPU index to embed in the generated in-memory config.
    repo_root:
        Path to the OpenReal2Sim repository root.  Auto-detected from
        this file's location when *None*.

    Returns
    -------
    (keys, cfg)
        *keys* — list of scene name strings (one per NPZ file).
        *cfg*  — in-memory config dict (same shape as config.yaml).
        Returns ``([], {})`` if neither *input_npz* nor *input_dir* is
        provided (caller should fall back to config-file-based logic).
    """
    if not input_npz and not input_dir:
        return [], {}

    if repo_root is None:
        repo_root = _repo_root_from_this_file()
    else:
        repo_root = Path(repo_root)

    default_outputs = repo_root / "outputs"

    # ── Gather NPZ paths ────────────────────────────────────────────────────
    if input_npz:
        npz_paths = [Path(input_npz)]
    else:
        npz_paths = scan_input_dir(input_dir)

    print(
        f"[npz_io] {len(npz_paths)} scene(s): "
        + ", ".join(p.stem for p in npz_paths)
    )

    keys = []
    for npz_path in npz_paths:
        npz_path = Path(npz_path)
        scene_name = npz_path.stem

        # ── Determine on-disk scene directory ───────────────────────────────
        if output_dir is not None:
            scene_output_dir = Path(output_dir) / scene_name
            scene_output_dir.mkdir(parents=True, exist_ok=True)
            # Symlink repo/outputs/{scene_name} → external dir
            default_outputs.mkdir(parents=True, exist_ok=True)
            _ensure_symlink(default_outputs / scene_name, scene_output_dir)
        else:
            scene_output_dir = default_outputs / scene_name
            scene_output_dir.mkdir(parents=True, exist_ok=True)

        # ── Initialise scene.pkl (mask + input_npz path, NO images) ─────────
        _init_scene_pkl(npz_path, scene_output_dir)
        keys.append(scene_name)

    cfg = make_minimal_cfg(keys, gpu=gpu)
    return keys, cfg


# ---------------------------------------------------------------------------
# Other public helpers
# ---------------------------------------------------------------------------

def scan_input_dir(input_dir) -> list:
    """Return a sorted list of ``*.npz`` paths found in *input_dir*."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {input_dir}")
    npz_files = sorted(input_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {input_dir}")
    return npz_files


def make_minimal_cfg(keys: list, gpu: str = "0") -> dict:
    """Return an in-memory config dict with the same shape as config.yaml.

    Allows ``compose_configs(key, cfg)`` to work without a real file on
    disk.
    """
    return {
        "keys": list(keys),
        "global": {
            "preprocess": {
                "fps": 1,
                "quality": 1,
                "resize": 1,
                "gpu": gpu,
                "depth_refinement": True,
            },
            "reconstruction": {
                "gpu": gpu,
                "bg_completion_mode": "moge",
                "collision_optimization_mode": "plane",
                "frame_to_reconstruct": 0,
                "bg_voxel_size": 0.005,
                "bg_poisson_depth": 10,
                "sam3d": {
                    "use_weighted": True,
                    "weight_source": "mixed",
                    "run_pose_optimization": False,
                    "pose_opt_optimize_scale": True,
                },
            },
            "simulation": {
                "physics": "default",
            },
        },
        "local": {},
    }
