#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Background depth inpainting with Prior-Depth-Anything.

Assumes MoGe (run_moge) has already been run and foreground depths + intrinsics
are saved in scene.pkl.  This script loads the existing depths, masks out
object regions, and uses Prior-Depth-Anything to fill in the missing depth.

Inputs:
    - outputs/{key_name}/scene/scene.pkl (must already contain "depths", "images", etc.)
Outputs:
    - outputs/{key_name}/scene/scene.pkl (adds/updates "bg_depths")
"""

import os
import sys
import argparse
from pathlib import Path
import yaml
import numpy as np
import pickle

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from openreal2sim.preprocess.utils.compose_config import compose_configs
from openreal2sim.preprocess.depth_prediction import homography_depth_align
from openreal2sim.utils.npz_io import load_images_from_scene



def dilate_bool_mask(binary_mask: np.ndarray, pixels: int = 4, shape: str = "ellipse") -> np.ndarray:
    import cv2
    if pixels == 0:
        return binary_mask
    shape_map = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect":    cv2.MORPH_RECT,
        "cross":   cv2.MORPH_CROSS,
    }
    k = cv2.getStructuringElement(shape_map.get(shape, cv2.MORPH_ELLIPSE),
                                  (2 * pixels + 1, 2 * pixels + 1))
    out = cv2.dilate(binary_mask.astype(np.uint8), k, iterations=1)
    return out.astype(bool)


def run_priorda_bg_inpainting(key_name: str, key_cfgs: dict):
    """
    Load existing MoGe depths from scene.pkl, then use Prior-Depth-Anything
    to inpaint depth in object-masked regions.

    The known (non-object) foreground depth serves as a sparse metric prior;
    Prior-Depth-Anything fills in the zeroed-out object regions while
    preserving the metric scale.
    """
    import torch
    import torch.nn.functional as F
    import matplotlib.cm as cm
    from PIL import Image
    from tqdm import tqdm

    device = torch.device(f"cuda:{key_cfgs['gpu']}")

    scene_path = Path("outputs") / key_name / "scene" / "scene.pkl"
    with open(scene_path, "rb") as f:
        scene_data = pickle.load(f)

    images = load_images_from_scene(scene_data)  # [N, H, W, 3], uint8
    depths = scene_data["depths"]      # [N, H, W], float32  (from MoGe)
    n_frames = images.shape[0]
    H, W = images.shape[1], images.shape[2]

    mask_dict = scene_data.get("mask", {})

    # Initialize Prior-Depth-Anything
    priorda_base = Path(__file__).resolve().parents[3] / "Prior-Depth-Anything"
    if str(priorda_base) not in sys.path:
        sys.path.insert(0, str(priorda_base))

    from prior_depth_anything import PriorDepthAnything
    priorda = PriorDepthAnything(device=str(device))

    bg_dir = Path("outputs") / key_name / "reconstruction" / "backgrounds"
    bg_depths = np.zeros_like(depths)
    debug_dir = Path("outputs") / key_name / "bg_depths_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    for frame_id in tqdm(range(n_frames), desc="[PriorDA] Bg-depth"):
        ref_depth = depths[frame_id].copy()  # [H, W], metric depth from MoGe
        frame_objs = mask_dict.get(frame_id, {})

        if not frame_objs:
            # No objects in this frame — bg depth equals fg depth
            bg_depths[frame_id] = ref_depth
            continue

        # Build combined object mask (regions to inpaint)
        combined_obj_mask = np.zeros((H, W), dtype=bool)
        ground_mask = np.zeros((H, W), dtype=bool)
        for oid, obj in frame_objs.items():
            name = obj["name"].lower()
            if "ground" in name:
                ground_mask |= obj["mask"]
                continue
            combined_obj_mask |= dilate_bool_mask(obj["mask"], pixels=key_cfgs.get("obj_dilate_pixels", 4))

        if not combined_obj_mask.any():
            bg_depths[frame_id] = ref_depth
            continue

        # Load the background (object-inpainted) image
        bg_frame_path = bg_dir / f'frame_{frame_id:05d}.jpg'
        if not bg_frame_path.exists():
            bg_frame_path = bg_dir / f'frame_{frame_id:05d}.png'
        if not bg_frame_path.exists():
            print(f"[PriorDA] Warning: missing background image for frame {frame_id}, using original")
            bg_image = images[frame_id]
        else:
            bg_image = np.array(Image.open(bg_frame_path).convert("RGB"))

        # Build sparse prior: known depth everywhere except inside object masks
        prior_depth = ref_depth.copy()
        prior_depth[combined_obj_mask] = 0.0  # zero = unknown for Prior-Depth-Anything

        # Run Prior-Depth-Anything on background image
        with torch.no_grad():
            pred_depth = priorda.infer_one_sample(
                image=torch.from_numpy(bg_image.copy()),
                prior=torch.from_numpy(prior_depth.astype(np.float32)),
                pattern="2000",
                visualize=False,
            )  # returns torch.Tensor [H, W]

        inpainted_depth = pred_depth.cpu().numpy().astype(np.float32)

        # Resize if Prior-Depth-Anything returned a different resolution
        if inpainted_depth.shape != (H, W):
            inpainted_depth = F.interpolate(
                torch.from_numpy(inpainted_depth)[None, None],
                size=(H, W), mode="nearest", align_corners=False
            ).squeeze().numpy()

        # Align inpainted depth using homography on ground plane
        if ground_mask.any():
            inpainted_depth = homography_depth_align(inpainted_depth, ref_depth, ground_mask)
        inpainted_depth = homography_depth_align(inpainted_depth, ref_depth, ~combined_obj_mask)

        # Compose: keep original depth outside object masks, use inpainted inside
        depth_bg_frame = ref_depth.copy()
        depth_bg_frame[combined_obj_mask] = inpainted_depth[combined_obj_mask]
        bg_depths[frame_id] = depth_bg_frame
        bg_depths[frame_id] = inpainted_depth

        # Debug visualisations
        for tag, d in [("fg", ref_depth), ("prior", prior_depth),
                       ("inpainted", inpainted_depth), ("composed", depth_bg_frame)]:
            d_min, d_max = d.min(), d.max()
            d_norm = (d - d_min) / (d_max - d_min + 1e-8)
            d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
            Image.fromarray(d_color).save(debug_dir / f"frame_{frame_id:05d}_{tag}.png")

    # Free Prior-Depth-Anything model
    del priorda
    torch.cuda.empty_cache()

    # ---- Save bg_depths to scene.pkl ----
    scene_data["bg_depths"] = bg_depths  # [N, H, W], float32
    with open(scene_path, "wb") as f:
        pickle.dump(scene_data, f)

    # ---- Visualise background depths ----
    if mask_dict:
        bg_depth_vis_dir = Path("outputs") / key_name / "bg_depths"
        bg_depth_vis_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_frames):
            d = bg_depths[i]
            d_min, d_max = d.min(), d.max()
            d_norm = (d - d_min) / (d_max - d_min + 1e-8)
            d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
            Image.fromarray(d_color).save(bg_depth_vis_dir / f"frame_{i:05d}.png")
        print(f"[PriorDA] Saved {n_frames} background depth maps to {bg_depth_vis_dir}")

    print(f"[Done] {key_name}")
    return


def main(
    config_file: str = "config/config.yaml",
    key_name: str = None,
    cfg_dict: dict = None,
):
    """Load config and run Prior-Depth-Anything bg inpainting.

    Parameters
    ----------
    cfg_dict:
        Optional in-memory config dict (same shape as config.yaml).
        When provided, *config_file* is ignored.
    """
    if cfg_dict is not None:
        cfg = cfg_dict
    else:
        with open(config_file, "r") as f:
            cfg = yaml.safe_load(f)

    if key_name is not None:
        keys = [key_name]
    else:
        keys = [k for k in cfg["keys"]]

    for key in keys:
        try:
            key_cfgs = compose_configs(key, cfg)
            print(f"[Info] Running Prior-Depth-Anything bg inpainting for: {key}")
            try:
                run_priorda_bg_inpainting(key, key_cfgs)
            except Exception as e:
                print(f"[Error] Failed to process {key} in depth_prediction_priorda: {e}")
                import traceback
                traceback.print_exc()


        except Exception as e:
            print(f"[Error] Failed to process {key} in depth_prediction_priorda.py: {e}")
            import traceback
            traceback.print_exc()
if __name__ == "__main__":
    # Add repo root to path
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    parser = argparse.ArgumentParser(description="Prior-Depth-Anything background depth inpainting.")
    # ── Config-file-based args (original) ────────────────────────────────────
    parser.add_argument("--key_name", type=str, default=None, help="Run only this key (config mode)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="YAML with keys: [lab1, ...]")
    # ── NPZ-based args (new) ─────────────────────────────────────────────────
    parser.add_argument("--input-npz", type=str, default=None, metavar="PATH",
                        help="Path to a single .npz scene file.")
    parser.add_argument("--input-dir", type=str, default=None, metavar="DIR",
                        help="Directory containing .npz scene files (multi-scene).")
    parser.add_argument("--output-dir", type=str, default=None, metavar="DIR",
                        help="External output root (per-scene symlinks created automatically).")
    parser.add_argument("--gpu", type=str, default="0", help="GPU index (default: 0)")
    args = parser.parse_args()

    if args.input_npz or args.input_dir:
        from openreal2sim.utils.npz_io import setup_keys_from_npz_args
        keys, cfg_dict = setup_keys_from_npz_args(
            input_npz=args.input_npz,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            gpu=args.gpu,
            repo_root=_REPO_ROOT,
        )
        main(key_name=None, cfg_dict=cfg_dict)
    else:
        main(args.config, args.key_name)
