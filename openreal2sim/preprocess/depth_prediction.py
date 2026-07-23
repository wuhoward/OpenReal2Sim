#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run depth and camera tracking from images
Inputs:
    - outputs/{key_name}/images/frame_00000.jpg, frame_00001.jpg, ...
    - outputs/{key_name}/scene/scene.pkl (with initial frames)
Outputs:
    - outputs/{key_name}/scene/scene.pkl (saving frames, depths, and camera infos)
Parameters:
    - 
Note:
    - if for a single image, running monocular metric depth prediction
    - if for multiple frames, running Mega-SaM pipeline
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import yaml
import numpy as np
import pickle

from openreal2sim.preprocess.utils.compose_config import compose_configs

# Lazy-loading helper for images stored in NPZ rather than scene.pkl
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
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

def huber_weights(residuals: np.ndarray, delta: float) -> np.ndarray:
    """Huber weights: w = 1 if |r| <= d else d/|r|."""
    abs_r = np.abs(residuals)
    w = np.ones_like(residuals, dtype=np.float64)
    mask = abs_r > delta
    w[mask] = (delta / (abs_r[mask] + 1e-12))
    return w

def robust_scale_shift_align(
    pred_depth: np.ndarray,
    ref_depth: np.ndarray,
    mask: np.ndarray,
    iters: int = 5,
    huber_delta: float = 0.02
):
    """
    Solve for a,b in:  a * pred_depth + b ≈ ref_depth, on the masked region.
    """
    assert pred_depth.shape == ref_depth.shape == mask.shape
    valid = (mask > 0) & np.isfinite(pred_depth) & np.isfinite(ref_depth) & (pred_depth > 0) & (ref_depth > 0)
    if valid.sum() < 100:
        ratio = np.median(ref_depth[valid]) / (np.median(pred_depth[valid]) + 1e-12)
        return float(ratio), 0.0

    x = pred_depth[valid].astype(np.float64)
    y = ref_depth[valid].astype(np.float64)

    A = np.stack([x, np.ones_like(x)], axis=1)
    w = np.ones_like(x, dtype=np.float64)

    for _ in range(iters):
        Aw = A * np.sqrt(w[:, None])
        yw = y * np.sqrt(w)
        params, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        a, b = params[0], params[1]
        r = (A @ params) - y
        med = np.median(r)
        mad = np.median(np.abs(r - med)) + 1e-12
        sigma = 1.4826 * mad
        delta = huber_delta if sigma < 1e-12 else huber_delta * sigma / max(sigma, 1e-12)
        w = huber_weights(r - med, delta)

    return float(a), float(b)

def homography_depth_align(bg_depth_pd: np.ndarray, ref_depth: np.ndarray, ground_mask: np.ndarray) -> np.ndarray:
    """
    Align bg_depth_pd to ref_depth using a projective transform found by
    cv2.findHomography on the ground-plane pixels.

    Strategy: for each ground pixel (u, v) we create a 2D point
      src = (u_n, d_bg / d_scale)  where u_n = u / W, d_scale = median(ref_depth[ground])
      dst = (u_n, d_ref / d_scale)
    findHomography finds H (with RANSAC) s.t. dst ≈ H * src in homogeneous
    (u, depth) space.  H is then applied to every pixel to get the aligned depth.
    Falls back to robust_scale_shift_align if ground pixels are too few or H is
    degenerate.
    """
    import cv2
    valid = (ground_mask
             & np.isfinite(bg_depth_pd) & np.isfinite(ref_depth)
             & (bg_depth_pd > 0) & (ref_depth > 0))
    ys, xs = np.where(valid)
    H_img, W_img = bg_depth_pd.shape

    if len(xs) < 10:
        a, b = robust_scale_shift_align(bg_depth_pd, ref_depth, ground_mask)
        return (a * bg_depth_pd + b).astype(np.float32)

    # Subsample for speed
    n_pts = min(len(xs), 4000)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(xs), n_pts, replace=False)

    us_n = xs[idx].astype(np.float32) / W_img   # normalise u -> [0, 1]
    vs_n = ys[idx].astype(np.float32) / H_img   # normalise v -> [0, 1]
    d_bg  = bg_depth_pd[ys[idx], xs[idx]].astype(np.float32)
    d_ref = ref_depth[ys[idx], xs[idx]].astype(np.float32)

    # Common depth normalisation for numerical stability
    d_scale = float(np.median(d_ref)) + 1e-8

    # 2-D correspondences in the (u, depth/d_scale) plane
    # Including v as a third float helps when the ground is wide
    src_pts = np.stack([us_n,            d_bg  / d_scale], axis=1)  # (N, 2)
    dst_pts = np.stack([us_n,            d_ref / d_scale], axis=1)  # (N, 2)

    H_mat, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 0.05)

    if H_mat is None:
        print("[homography_depth_align] findHomography returned None; falling back to scale-shift.")
        a, b = robust_scale_shift_align(bg_depth_pd, ref_depth, ground_mask)
        return (a * bg_depth_pd + b).astype(np.float32)

    # Apply H to the full depth map
    all_v, all_u = np.mgrid[0:H_img, 0:W_img]
    us_all_n = (all_u / W_img).astype(np.float32).ravel()
    d_bg_all_n = (bg_depth_pd / d_scale).astype(np.float32).ravel()

    src_all = np.stack([us_all_n, d_bg_all_n], axis=1).reshape(-1, 1, 2)
    dst_all = cv2.perspectiveTransform(src_all, H_mat).reshape(-1, 2)

    d_aligned = (dst_all[:, 1] * d_scale).reshape(H_img, W_img)
    d_aligned = np.clip(d_aligned, 0, None).astype(np.float32)
    return d_aligned


def poisson_blend_depth(src_depth: np.ndarray, target_depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Standard Poisson blending for 1D float32 depth maps.
    Blends the gradients of src_depth into target_depth inside the mask.
    mask: boolean array where True means the region to blend.
    """
    from scipy.sparse import lil_matrix, csr_matrix
    from scipy.sparse.linalg import spsolve
    
    H, W = src_depth.shape
    mask = mask > 0

    y_idx, x_idx = np.nonzero(mask)
    num_pixels = len(y_idx)
    
    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[y_idx, x_idx] = np.arange(num_pixels)
    
    A = lil_matrix((num_pixels, num_pixels), dtype=np.float64)
    b = np.zeros(num_pixels, dtype=np.float64)
    
    for i in range(num_pixels):
        y, x = y_idx[i], x_idx[i]
        
        val_center = src_depth[y, x]
        val_top = src_depth[y-1, x] if y > 0 else val_center
        val_bottom = src_depth[y+1, x] if y < H-1 else val_center
        val_left = src_depth[y, x-1] if x > 0 else val_center
        val_right = src_depth[y, x+1] if x < W-1 else val_center
        lap_src = 4 * val_center - val_top - val_bottom - val_left - val_right
        
        A[i, i] = 4
        b[i] = lap_src
        
        for ny, nx in [(y-1, x), (y+1, x), (y, x-1), (y, x+1)]:
            if ny >= 0 and ny < H and nx >= 0 and nx < W:
                ni = idx_map[ny, nx]
                if ni >= 0:
                    A[i, ni] = -1
                else:
                    b[i] += target_depth[ny, nx]
            else:
                b[i] += target_depth[min(max(ny, 0), H-1), min(max(nx, 0), W-1)]
                
    A = A.tocsr()
    x_ans = spsolve(A, b)
    
    out_depth = target_depth.copy()
    out_depth[y_idx, x_idx] = x_ans
    return out_depth



def run(cmd_list, env):
    """Run a command and stream output; raise on non-zero exit."""
    print("Running:", " ".join(str(x) for x in cmd_list))
    subprocess.run(cmd_list, check=True, env=env)


def run_megasam(video_name: str, key_cfgs: dict):
    gpu = key_cfgs["gpu"]

    base_dir = Path.cwd()
    data_dir = base_dir / "outputs" / video_name
    frame_dir = data_dir / "images"
    depth_anything_dir = data_dir / "geometry" / "depthanything"
    uni_depth_dir = data_dir / "geometry" / "unidepth"
    recon_dir = data_dir / "geometry" / "reconstruction"

    depth_anything_dir.mkdir(parents=True, exist_ok=True)
    uni_depth_dir.mkdir(parents=True, exist_ok=True)
    recon_dir.mkdir(parents=True, exist_ok=True)

    # Common environment (GPU binding)
    env_base = os.environ.copy()
    env_base["CUDA_VISIBLE_DEVICES"] = gpu

    # 1) DepthAnything
    env_da = env_base.copy()
    da_py_path = str(base_dir / "third_party" / "mega-sam")
    env_da["PYTHONPATH"] = env_da.get("PYTHONPATH", "")
    env_da["PYTHONPATH"] = (env_da["PYTHONPATH"] + os.pathsep if env_da["PYTHONPATH"] else "") + da_py_path

    run([
        "python",
        str(base_dir / "third_party" / "mega-sam" / "Depth-Anything" / "run_videos.py"),
        "--encoder", "vitl",
        "--load-from", str(base_dir / "third_party" / "mega-sam" / "Depth-Anything" / "checkpoints" / "depth_anything_vitl14.pth"),
        "--img-path", str(frame_dir),
        "--outdir", str(depth_anything_dir)
    ], env_da)

    # 2) UniDepth
    env_uni = env_base.copy()
    uni_py_path = str(base_dir / "third_party" / "mega-sam" / "UniDepth")
    env_uni["PYTHONPATH"] = env_uni.get("PYTHONPATH", "")
    env_uni["PYTHONPATH"] = (env_uni["PYTHONPATH"] + os.pathsep if env_uni["PYTHONPATH"] else "") + uni_py_path

    run([
        "python",
        str(base_dir / "third_party" / "mega-sam" / "UniDepth" / "scripts" / "demo_mega-sam.py"),
        "--img-path", str(frame_dir),
        "--outdir", str(uni_depth_dir)
    ], env_uni)

    # 3) Camera Tracking
    env_track = env_base.copy()
    base_path = str(base_dir / "third_party" / "mega-sam" / "base")
    droid_path = str(base_dir / "third_party" / "mega-sam" / "base" / "droid_slam")
    parts = [p for p in [env_track.get("PYTHONPATH", ""), base_path, droid_path] if p]
    env_track["PYTHONPATH"] = os.pathsep.join(parts)

    ckpt_path = base_dir / "third_party" / "mega-sam" / "checkpoints" / "megasam_final.pth"
    run([
        "python",
        str(base_dir / "third_party" / "mega-sam" / "camera_tracking_scripts" / "test_demo.py"),
        "--datapath=" + str(frame_dir),
        "--weights=" + str(ckpt_path),
        "--output_path", str(recon_dir),
        "--mono_depth_path", str(depth_anything_dir),
        "--metric_depth_path", str(uni_depth_dir),
        "--disable_vis"
    ], env_track)

    # 4) RAFT Optical Flow
    env_raft = env_base.copy()
    raft_core_path = str(base_dir / "third_party" / "mega-sam" / "cvd_opt" / "core")
    env_raft["PYTHONPATH"] = env_raft.get("PYTHONPATH", "")
    env_raft["PYTHONPATH"] = (env_raft["PYTHONPATH"] + os.pathsep if env_raft["PYTHONPATH"] else "") + raft_core_path

    run([
        "python",
        str(base_dir / "third_party" / "mega-sam" / "cvd_opt" / "preprocess_flow.py"),
        "--datapath=" + str(frame_dir),
        "--model=" + str(base_dir / "third_party" / "mega-sam" / "cvd_opt" / "raft-things.pth"),
        "--output_path", str(recon_dir),
        "--mixed_precision"
    ], env_raft)

    # 5) CVD optimization
    env_cvd = env_base.copy()
    run([
        "python",
        str(base_dir / "third_party" / "mega-sam" / "cvd_opt" / "cvd_opt.py"),
        "--output_dir", str(recon_dir),
        "--data_dir", str(recon_dir),
        "--image_dir", str(data_dir / "resized_images"),
        "--w_grad", "2.0",
        "--w_normal", "5.0"
    ], env_cvd)

    # 6) Saving scene.pkl
    recon_npz_path = recon_dir / "sgd_cvd_hr.npz"
    recon_npz = np.load(recon_npz_path)
    scene_path = data_dir / "scene" / "scene.pkl"
    # Load existing scene.pkl to preserve keys (e.g. "mask", "recon")
    if scene_path.exists():
        with open(scene_path, "rb") as f:
            saved_dict = pickle.load(f)
    else:
        saved_dict = {}
    saved_dict.update({
        "images": recon_npz["images"], # [N, H, W, 3], uint8
        "depths": recon_npz["depths"], # [N, H, W], float32
        "intrinsics": recon_npz["intrinsic"], # [3, 3], float32
        "extrinsics": recon_npz["cam_c2w"], # [N, 4, 4], float32 camera to world transform
        "n_frames": recon_npz["images"].shape[0], # N
        "height": recon_npz["images"].shape[1],
        "width": recon_npz["images"].shape[2]
    })
    with open(scene_path, "wb") as f:
        pickle.dump(saved_dict, f)

    # 7) Visualizing depths
    import matplotlib.cm as cm
    from PIL import Image
    depth_vis_dir = data_dir / "depths"
    depth_vis_dir.mkdir(parents=True, exist_ok=True)
    depths = recon_npz["depths"]
    n_frames = depths.shape[0]
    for i in range(n_frames):
        d = depths[i]
        d_min, d_max = d.min(), d.max()
        d_norm = (d - d_min) / (d_max - d_min + 1e-8)
        d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
        Image.fromarray(d_color).save(depth_vis_dir / f"frame_{i:05d}.png")
    print(f"[Mega-SaM] Saved {n_frames} depth maps to {depth_vis_dir}")
    print(f"[Done] {video_name}")

def run_moge(key_name: str, key_cfgs: dict):
    """
    Run MoGe-2 depth predictor on single or multi-frame RGB images.
    For each frame, computes foreground depth if not already present.
    Also generates per-object background depths (bg_depths) when
    use_per_obj_recon is enabled.
    """
    import torch
    import matplotlib.cm as cm
    from PIL import Image
    from tqdm import tqdm
    from moge.model.v2 import MoGeModel

    device = torch.device(f"cuda:{key_cfgs['gpu']}")
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device).eval()

    scene_path = Path("outputs") / key_name / "scene" / "scene.pkl"
    with open(scene_path, "rb") as f:
        scene_data = pickle.load(f)

    images = load_images_from_scene(scene_data)  # [N, H, W, 3], uint8
    n_frames = images.shape[0]
    H, W = images.shape[1], images.shape[2]


    existing_depths = scene_data.get("depths", None)  # [N, H, W] or None
    depths = np.zeros((n_frames, H, W), dtype=np.float32)
    intrinsics = scene_data.get("intrinsics", None)  # [3, 3] or None

    # ---- Foreground depth prediction per frame ----
    with torch.no_grad():
        for i in tqdm(range(n_frames), desc="[MoGe] Fg-depth"):
            # Skip frames that already have depth
            if existing_depths is not None and existing_depths.shape[0] > i:
                if np.any(existing_depths[i] > 0):
                    depths[i] = existing_depths[i]
                    continue

            image = images[i]  # [H, W, 3], uint8
            inp = torch.tensor(image / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
            out = model.infer(inp[0])
            depths[i] = out["depth"].detach().float().cpu().numpy()  # [H, W]

            # Derive intrinsics from the first frame that we predict
            if intrinsics is None:
                raw_intr = out["intrinsics"].detach().float().cpu().numpy()  # [3, 3], normalised
                fx, fy = raw_intr[0, 0], raw_intr[1, 1]
                cx, cy = raw_intr[0, 2], raw_intr[1, 2]
                intrinsics = np.array(
                    [fx * W, 0, cx * W,
                     0, fy * H, cy * H,
                     0, 0, 1], dtype=np.float32
                ).reshape(3, 3)

    # If no frame was predicted (all skipped) and intrinsics is still None,
    # fall back to existing intrinsics in scene_data.
    if intrinsics is None:
        intrinsics = scene_data.get("intrinsics", np.eye(3, dtype=np.float32))

    # ---- Background depth inpainting ----
    mask_dict = scene_data.get("mask", {})
    use_per_obj_recon = key_cfgs.get("use_per_obj_recon", False)
    bg_per_obj_dir = Path("outputs") / key_name / "reconstruction" / "backgrounds_per_obj"
    bg_dir = Path("outputs") / key_name / "reconstruction" / "backgrounds"

    # Alignment mode: "per_frame" (default) or "single_frame"
    bg_align_mode = key_cfgs.get("bg_align_mode", "single_frame")
    bg_align_ref_frame = key_cfgs.get("bg_align_ref_frame", 3)

    bg_depths = np.zeros_like(depths)
    for frame_id in tqdm(range(n_frames), desc="[MoGe] Bg-depth"):
        ref_depth = depths[frame_id].copy()  # [H, W]
        depth_bg_frame = ref_depth.copy()
        frame_objs = mask_dict.get(frame_id, {})

        if bg_align_mode == "single_frame":
            # ── Single-frame mode: per-frame (a,b) fitted on ground mask, fill all objects at once ──
            bg_frame_path = bg_dir / f'frame_{frame_id:05d}.jpg'
            if bg_frame_path.exists() and frame_objs:
                bg_image = np.array(Image.open(bg_frame_path))
                with torch.no_grad():
                    inp = torch.tensor(bg_image / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
                    out = model.infer(inp[0])
                    bg_depth_pd = out["depth"].detach().float().cpu().numpy()

                # Build ground mask for this frame
                ground_mask = np.zeros((H, W), dtype=bool)
                for oid, obj in frame_objs.items():
                    name = obj["name"].lower()
                    if "ground" in name:
                        ground_mask |= obj["mask"]

                # Align using ground plane homography in (u, depth) space
                bg_depth_aligned = homography_depth_align(bg_depth_pd, ref_depth, ground_mask)

                # Build combined object mask for this frame and fill all at once
                combined_obj_mask = np.zeros((H, W), dtype=bool)
                for oid, obj in frame_objs.items():
                    name = obj["name"].lower()
                    if "ground" in name:
                        continue
                    combined_obj_mask |= dilate_bool_mask(obj["mask"], pixels=key_cfgs.get("obj_dilate_pixels", 4))

                depth_bg_frame[combined_obj_mask] = bg_depth_aligned[combined_obj_mask]

                # Debug: save raw and aligned bg depth visualizations
                debug_dir = Path("outputs") / key_name / "bg_depths_debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                for tag, d in [("raw", bg_depth_pd), ("aligned", bg_depth_aligned)]:
                    d_min, d_max = d.min(), d.max()
                    d_norm = (d - d_min) / (d_max - d_min + 1e-8)
                    d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
                    Image.fromarray(d_color).save(debug_dir / f"frame_{frame_id:05d}_{tag}.png")

        elif use_per_obj_recon:
            # ── Per-object mode: run MoGe separately on each per-object inpainted image ──
            for oid, obj in frame_objs.items():
                name = obj["name"].lower()
                if "ground" in name:
                    continue

                per_obj_path = bg_per_obj_dir / f'frame_{frame_id:05d}_{oid}_{name}.jpg'
                if not per_obj_path.exists():
                    continue

                per_obj_image = np.array(Image.open(per_obj_path))  # [H, W, 3]
                with torch.no_grad():
                    inp = torch.tensor(per_obj_image / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
                    out = model.infer(inp[0])
                    depth_pd = out["depth"].detach().float().cpu().numpy()  # [H, W]

                    single_obj_mask = dilate_bool_mask(obj["mask"], pixels=key_cfgs.get("obj_dilate_pixels", 4))

                    bg_region = ~single_obj_mask
                    a, b = robust_scale_shift_align(depth_pd, ref_depth, bg_region)
                    depth_pd_aligned = (a * depth_pd + b).astype(np.float32)

                    depth_align = poisson_blend_depth(
                        src_depth=depth_pd_aligned,
                        target_depth=ref_depth,
                        mask=single_obj_mask
                    ).astype(np.float32)

                    depth_bg_frame[single_obj_mask] = depth_align[single_obj_mask]

                    # Per-object depth visualisation
                    d_min, d_max = depth_align.min(), depth_align.max()
                    d_norm = (depth_align - d_min) / (d_max - d_min + 1e-8)
                    d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
                    Image.fromarray(d_color).save(bg_per_obj_dir / f"frame_{frame_id:05d}_{oid}_{name}_depth.png")

        else:
            # ── Per-frame whole-frame mode: run MoGe once per frame, blend per object ──
            bg_frame_path = bg_dir / f'frame_{frame_id:05d}.jpg'
            if bg_frame_path.exists() and frame_objs:
                bg_image = np.array(Image.open(bg_frame_path))  # [H, W, 3]
                with torch.no_grad():
                    inp = torch.tensor(bg_image / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
                    out = model.infer(inp[0])
                    bg_depth_pd = out["depth"].detach().float().cpu().numpy()  # [H, W]

                for oid, obj in frame_objs.items():
                    name = obj["name"].lower()
                    if "ground" in name:
                        continue

                    single_obj_mask = dilate_bool_mask(obj["mask"], pixels=key_cfgs.get("obj_dilate_pixels", 4))

                    bg_region = ~single_obj_mask
                    a, b = robust_scale_shift_align(bg_depth_pd, ref_depth, bg_region)
                    bg_depth_aligned = (a * bg_depth_pd + b).astype(np.float32)

                    depth_align = poisson_blend_depth(
                        src_depth=bg_depth_aligned,
                        target_depth=ref_depth,
                        mask=single_obj_mask
                    ).astype(np.float32)

                    depth_bg_frame[single_obj_mask] = depth_align[single_obj_mask]

        bg_depths[frame_id] = depth_bg_frame

    # ---- Save to scene.pkl ----
    saved_dict = scene_data
    saved_dict.update({
        "images": images,  # [N, H, W, 3], uint8
        "depths": depths,  # [N, H, W], float32
        "bg_depths": bg_depths,  # [N, H, W], float32
        "intrinsics": intrinsics,  # [3, 3], float32
        "extrinsics": scene_data.get("extrinsics", np.eye(4, dtype=np.float32)[np.newaxis, ...].repeat(n_frames, axis=0)),  # [N, 4, 4]
        "n_frames": n_frames,
        "height": H,
        "width": W,
    })
    with open(scene_path, "wb") as f:
        pickle.dump(saved_dict, f)

    # ---- Visualise foreground depths ----
    depth_vis_dir = Path("outputs") / key_name / "depths"
    depth_vis_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_frames):
        d = depths[i]
        d_min, d_max = d.min(), d.max()
        d_norm = (d - d_min) / (d_max - d_min + 1e-8)
        d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
        Image.fromarray(d_color).save(depth_vis_dir / f"frame_{i:05d}.png")
    print(f"[MoGe] Saved {n_frames} foreground depth maps to {depth_vis_dir}")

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
        print(f"[MoGe] Saved {n_frames} background depth maps to {bg_depth_vis_dir}")

    print(f"[Done] {key_name}")
    return

def run_mapanything(key_name: str, key_cfgs: dict):
    """
    Run MapAnything for multi-frame metric 3D reconstruction.
    Produces metric depth, intrinsics, and camera poses for all frames.
    Runs on both foreground (original) and background (inpainted) images.
    """
    import torch

    base_dir = Path.cwd()
    mapanything_dir = base_dir / "third_party" / "map-anything"
    if str(mapanything_dir) not in sys.path:
        sys.path.insert(0, str(mapanything_dir))

    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    gpu = key_cfgs["gpu"]
    device = torch.device(f"cuda:{gpu}")

    scene_path = Path("outputs") / key_name / "scene" / "scene.pkl"
    with open(scene_path, "rb") as f:
        scene_data = pickle.load(f)
    images = load_images_from_scene(scene_data)  # [N, H, W, 3], uint8

    n_frames = images.shape[0]
    orig_H, orig_W = images.shape[1], images.shape[2]

    # Load model once
    model = MapAnything.from_pretrained("facebook/map-anything").to(device).eval()

    def _resize_depths(depths, intrinsics):
        """Resize depths to original image resolution and rescale intrinsics."""
        pred_h, pred_w = depths.shape[1], depths.shape[2]
        if (pred_h != orig_H) or (pred_w != orig_W):
            print(f"[MapAnything] Resizing depths from ({pred_h}, {pred_w}) to ({orig_H}, {orig_W})")
            depths_tensor = torch.from_numpy(depths).unsqueeze(1)
            depths_tensor = torch.nn.functional.interpolate(
                depths_tensor, size=(orig_H, orig_W), mode="bilinear", align_corners=False
            )
            depths = depths_tensor.squeeze(1).numpy()
            sx = orig_W / pred_w
            sy = orig_H / pred_h
            intrinsics[0, :] *= sx
            intrinsics[1, :] *= sy
        return depths, intrinsics

    '''bg_dir = Path("outputs") / key_name / "reconstruction" / "backgrounds"
    if not (bg_dir.exists() and any(bg_dir.iterdir())):
        print(f"[Warning] No background images found at {bg_dir}, skipping background depth.")
        return'''

    from mapanything.utils.image import preprocess_inputs
    import numpy as np
    from PIL import Image
    import matplotlib.cm as cm

    print(f"[MapAnything] Preparing to run conditional inference on {n_frames} background frames.")
    views_example = []
    intrinsics_torch = torch.from_numpy(scene_data["intrinsics"].astype(np.float32))

    for i in range(n_frames):
        '''bg_path = bg_dir / f"frame_{i:05d}.jpg"
        if not bg_path.exists():
            bg_path = bg_dir / f"frame_{i:05d}.png"
            
        if bg_path.exists():
            bg_image = np.array(Image.open(bg_path).convert("RGB"))
        else:
            print(f"[MapAnything] Warning: missing background image {bg_path}")
            bg_image = np.zeros((orig_H, orig_W, 3), dtype=np.uint8)'''
        bg_image = images[i]
        pose_torch = torch.from_numpy(scene_data["extrinsics"][i].astype(np.float32))

        view = {
            "img": torch.from_numpy(bg_image),
            #"intrinsics": intrinsics_torch,
            #"camera_poses": pose_torch,
            #"is_metric_scale": torch.tensor([True], dtype=torch.bool),
        }
        views_example.append(view)

    print("[MapAnything] Preprocessing inputs...")
    processed_views = preprocess_inputs(views_example, verbose=False)

    print(f"[MapAnything] Running MapAnything inference on {n_frames} frames...")
    with torch.no_grad():
        predictions = model.infer(
            processed_views,
            memory_efficient_inference=True,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=False,
            mask_edges=False,
            apply_confidence_mask=True,
            confidence_percentile=20,
            use_multiview_confidence=True,
        )

    # Extract background depths, camera poses, and intrinsics
    depths_list = []
    poses_list = []
    for pred in predictions:
        depth = pred["depth_z"].detach().float().cpu().numpy().squeeze(0).squeeze(-1)
        depths_list.append(depth)
        camera_pose = pred["camera_poses"][0].detach().float().cpu().numpy()  # (4, 4) cam2world
        poses_list.append(camera_pose)
        
    bg_depths = np.stack(depths_list, axis=0) # [N, h, w]
    extrinsics = np.stack(poses_list, axis=0) # [N, 4, 4] cam2world

    # Extract intrinsics from MapAnything (use first view as reference)
    intrinsics = predictions[0]["intrinsics"][0].detach().float().cpu().numpy()  # [3, 3]
    
    # Resize depths to original image size (also rescales intrinsics in-place)
    bg_depths, intrinsics = _resize_depths(bg_depths, intrinsics)

    # ----- Align depths if single_frame mode -----
    '''mask_dict = scene_data.get("mask", {})
    depths = scene_data.get("depths", None)

    if depths is not None:
        for frame_id in range(n_frames):
            frame_objs = mask_dict.get(frame_id, {})
            if frame_objs:
                bg_depth_pd = bg_depths[frame_id]
                ref_depth = depths[frame_id].copy()
                depth_bg_frame = ref_depth.copy()

                # Build ground mask for this frame
                ground_mask = np.zeros((orig_H, orig_W), dtype=bool)
                for oid, obj in frame_objs.items():
                    name = obj["name"].lower()
                    if "ground" in name:
                        ground_mask |= obj["mask"]

                # Align using ground plane homography in (u, depth) space
                bg_depth_aligned = homography_depth_align(bg_depth_pd, ref_depth, ground_mask)

                # Build combined object mask for this frame and fill all at once
                combined_obj_mask = np.zeros((orig_H, orig_W), dtype=bool)
                for oid, obj in frame_objs.items():
                    name = obj["name"].lower()
                    if "ground" in name:
                        continue
                    combined_obj_mask |= dilate_bool_mask(obj["mask"], pixels=key_cfgs.get("obj_dilate_pixels", 4))

                depth_bg_frame[combined_obj_mask] = bg_depth_aligned[combined_obj_mask]
                bg_depths[frame_id] = depth_bg_frame

                # Debug: save raw and aligned bg depth visualizations
                debug_dir = Path("outputs") / key_name / "bg_depths_debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                for tag, d in [("raw", bg_depth_pd), ("aligned", bg_depth_aligned)]:
                    d_min, d_max = d.min(), d.max()
                    d_norm = (d - d_min) / (d_max - d_min + 1e-8)
                    d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
                    Image.fromarray(d_color).save(debug_dir / f"frame_{frame_id:05d}_{tag}.png")'''
    # ---------------------------------------------

    # Save to scene.pkl
    #scene_data["bg_depths"] = bg_depths
    scene_data["depths"] = bg_depths
    scene_data["extrinsics"] = extrinsics  # [N, 4, 4] cam2world from MapAnything
    scene_data["intrinsics"] = intrinsics  # [3, 3] from MapAnything (rescaled to original resolution)
    with open(scene_path, "wb") as f:
        pickle.dump(scene_data, f)

    # Save depth visualizations with Viridis colormap
    bg_depth_vis_dir = Path("outputs") / key_name / "bg_depths"
    bg_depth_vis_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_frames):
        d = bg_depths[i]
        d_min, d_max = d.min(), d.max()
        d_norm = (d - d_min) / (d_max - d_min + 1e-8)
        d_color = (cm.viridis(d_norm)[:, :, :3] * 255).astype(np.uint8)
        Image.fromarray(d_color).save(bg_depth_vis_dir / f"frame_{i:05d}.png")
        
    print(f"[MapAnything] Saved {n_frames} background depth maps to {bg_depth_vis_dir}")
    print(f"[Done] {key_name}")
    return



def main(
    config_file: str = "config/config.yaml",
    key_name: str = None,
    cfg_dict: dict = None,
):
    """Load config and run depth prediction.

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
            depth_predictor = key_cfgs.get("depth_predictor", "moge")

            if depth_predictor == "mapanything":
                print(f"[Info] Running map-anything for: {key}")
                run_mapanything(key, key_cfgs)
            elif depth_predictor == "megasam":
                print(f"[Info] Running mega-sam for: {key}")
                run_megasam(key, key_cfgs)
            else:  # "moge" or default
                print(f"[Info] Running moge for: {key}")
                run_moge(key, key_cfgs)


        except Exception as e:
            print(f"[Error] Failed to process {key} in depth_prediction.py: {e}")
            import traceback
            traceback.print_exc()
if __name__ == "__main__":
    # Add repo root to path
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    import sys as _sys
    if str(_REPO_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_REPO_ROOT))

    parser = argparse.ArgumentParser(description="OpenReal2Sim depth prediction.")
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