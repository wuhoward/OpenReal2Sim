#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate textured meshes for each segmented object in the scene.
Use MV-SAM3D instead of Hunyuan3D. Pass existing point clouds/pointmap instead of recomputing DA3.
"""

import os, pickle, json, random, sys, argparse
from pathlib import Path
import numpy as np

from PIL import Image
import yaml
import torch
import trimesh

# Lazy-loading helper — images may live in NPZ rather than scene.pkl
_NPZ_IO_ROOT = Path(__file__).resolve().parents[3]
if str(_NPZ_IO_ROOT) not in sys.path:
    sys.path.insert(0, str(_NPZ_IO_ROOT))
from openreal2sim.utils.npz_io import load_images_from_scene

base_dir = Path.cwd()
output_dir = base_dir / "outputs"
# Add MV-SAM3D repo dir
MV_SAM3D_DIR = '/home/haoningwu_google_com/MV-SAM3D'
if MV_SAM3D_DIR not in sys.path:
    sys.path.insert(0, MV_SAM3D_DIR)

# Import inference
notebook_dir = os.path.join(MV_SAM3D_DIR, "notebook")
if notebook_dir not in sys.path:
    sys.path.insert(0, notebook_dir)
from inference import Inference
from sam3d_objects.utils.latent_weighting import WeightingConfig
from run_inference_weighted import (
    compute_self_occlusion_for_all_views,
    convert_da3_extrinsics_to_camera_poses,
)

def depth_to_pointmap(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """
    Convert depth map to 3D pointmap in standard camera coordinate system
    (X: right, Y: down, Z: forward/depth)
    depth: (H, W) float array
    intrinsics: (3, 3) matrix
    returns: (3, H, W) pointmap
    """
    H, W = depth.shape
    v, u = np.indices((H, W))
    
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    
    Z = depth
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    
    return np.stack([X, Y, Z], axis=0).astype(np.float32)

def save_object_png(orig_img: Image.Image,
                    mask: np.ndarray,
                    out_png: Path,
                    bbox=None,
                    margin: int = 5):
    h, w = mask.shape
    if bbox is None:
        ys, xs = np.where(mask)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    else:
        x1, y1, x2, y2 = map(int, bbox)

    x1 -= margin; y1 -= margin; x2 += margin; y2 += margin
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w - 1), min(y2, h - 1)

    crop_rgb = orig_img.crop((x1, y1, x2 + 1, y2 + 1)).convert("RGBA")
    crop_mask = mask[y1:y2 + 1, x1:x2 + 1]

    alpha = np.zeros((*crop_mask.shape, 1), np.uint8)
    alpha[crop_mask] = 255
    crop_rgb.putalpha(Image.fromarray(alpha.squeeze(), mode="L"))

    short_side = min(crop_rgb.width, crop_rgb.height)
    if short_side < 128:
        scale = 128 / short_side
        new_w = int(round(crop_rgb.width * scale))
        new_h = int(round(crop_rgb.height * scale))
        crop_rgb = crop_rgb.resize((new_w, new_h), Image.LANCZOS)

    crop_rgb.save(out_png)

def bake_vertex_colors_to_texture(
    mesh: trimesh.Trimesh,
    texture_size: int = 2048,
) -> trimesh.Trimesh:
    """
    Convert a vertex-colored trimesh to a UV-mapped, texture-baked trimesh so that
    MuJoCo (which does not support vertex colors) can display it correctly.

    Steps:
      1. UV-unwrap with xatlas.
      2. For each UV texel, find the nearest mesh vertex and copy its color.
      3. Inpaint empty texels.
      4. Wrap the result as a PBRMaterial and return a new Trimesh.
    """
    import cv2
    try:
        import xatlas
    except ImportError:
        print("[Warning] xatlas not installed – vertex colors will NOT be baked. "
              "Install with: pip install xatlas")
        return mesh

    vertices = mesh.vertices  # (V, 3)
    faces    = mesh.faces     # (F, 3)

    # Extract per-vertex RGB (0-255)
    vc = mesh.visual.vertex_colors  # (V, 4) uint8
    if vc is None:
        return mesh
    vc_rgb = vc[:, :3].astype(np.float32)  # (V, 3)

    # ---- 1. UV unwrap ----
    vmapping, indices, uvs = xatlas.parametrize(vertices, faces)
    # vmapping: (V_new,) → original vertex index
    # indices:  (F, 3)   new face indices into V_new vertices
    # uvs:      (V_new, 2) in [0, 1]
    vertices_new = vertices[vmapping]
    vc_new       = vc_rgb[vmapping]  # per-new-vertex color

    # ---- 2. Rasterize vertex colors into a texture ----
    T = texture_size
    texture   = np.zeros((T, T, 3), dtype=np.float32)
    weight    = np.zeros((T, T),    dtype=np.float32)

    # Convert UVs to pixel coords (origin at top-left; v is flipped)
    px = (uvs[:, 0] * (T - 1)).astype(np.int32).clip(0, T - 1)
    py = ((1.0 - uvs[:, 1]) * (T - 1)).astype(np.int32).clip(0, T - 1)

    np.add.at(texture, (py, px), vc_new)
    np.add.at(weight,  (py, px), 1.0)

    # Also rasterize triangle interiors via barycentric interpolation
    for tri in indices:
        u0, u1, u2 = uvs[tri[0]], uvs[tri[1]], uvs[tri[2]]
        c0, c1, c2 = vc_new[tri[0]], vc_new[tri[1]], vc_new[tri[2]]
        # bounding box in pixel space
        x0 = int(min(u0[0], u1[0], u2[0]) * T)
        x1 = int(max(u0[0], u1[0], u2[0]) * T) + 1
        y0 = int((1 - max(u0[1], u1[1], u2[1])) * T)
        y1 = int((1 - min(u0[1], u1[1], u2[1])) * T) + 1
        x0, x1 = max(x0, 0), min(x1, T)
        y0, y1 = max(y0, 0), min(y1, T)

        for yy in range(y0, y1):
            for xx in range(x0, x1):
                # pixel center in UV space
                pu = (xx + 0.5) / T
                pv = 1.0 - (yy + 0.5) / T
                # barycentric coords
                denom = ((u1[1]-u2[1])*(u0[0]-u2[0]) + (u2[0]-u1[0])*(u0[1]-u2[1]))
                if abs(denom) < 1e-10:
                    continue
                l0 = ((u1[1]-u2[1])*(pu-u2[0]) + (u2[0]-u1[0])*(pv-u2[1])) / denom
                l1 = ((u2[1]-u0[1])*(pu-u2[0]) + (u0[0]-u2[0])*(pv-u2[1])) / denom
                l2 = 1.0 - l0 - l1
                if l0 >= 0 and l1 >= 0 and l2 >= 0:
                    color = l0 * c0 + l1 * c1 + l2 * c2
                    texture[yy, xx] += color
                    weight[yy, xx]  += 1.0

    mask_filled = weight > 0
    texture[mask_filled] /= weight[mask_filled, None]

    # ---- 3. Inpaint empty texels ----
    inpaint_mask = (~mask_filled).astype(np.uint8)
    texture_u8   = texture.clip(0, 255).astype(np.uint8)
    texture_u8   = cv2.inpaint(texture_u8, inpaint_mask, 3, cv2.INPAINT_TELEA)

    # ---- 4. Build new trimesh with PBR material ----
    tex_img  = Image.fromarray(texture_u8)
    material = trimesh.visual.material.PBRMaterial(
        roughnessFactor=1.0,
        baseColorTexture=tex_img,
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
    )
    new_mesh = trimesh.Trimesh(
        vertices=vertices_new,
        faces=indices,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
        process=False,
    )
    return new_mesh


def load_obj_masks_all_frames(data: dict):
    objs = {}
    for frame_idx in sorted(data.keys()):
        frame_objs = data[frame_idx]
        for oid, item in frame_objs.items():
            lbl = item["name"]
            if lbl in ("hand", "ground", "robot"):
                continue
            if oid not in objs:
                objs[oid] = {
                    "oid": oid,
                    "name": lbl,
                    "frames": [],
                }
            objs[oid]["frames"].append({
                "frame_idx": frame_idx,
                "mask": item["mask"].astype(bool),
                "bbox": item["bbox"],
            })
    return objs

def _get_sam3d_cfg(key: str, raw_cfg: dict) -> dict:
    """Merge global and local reconstruction.sam3d settings for a given key."""
    global_sam3d = raw_cfg.get("global", {}).get("reconstruction", {}).get("sam3d", {})
    local_sam3d = raw_cfg.get("local", {}).get(key, {}).get("reconstruction", {}).get("sam3d", {})
    merged = {**global_sam3d, **local_sam3d}
    return merged

def object_mesh_generation_sam3d(keys, key_scene_dicts, key_cfgs, raw_cfg=None):
    config_path = "/home/haoningwu_google_com/sam-3d-objects/checkpoints/hf/pipeline.yaml"
    print(f"[Info] Loading MV-SAM3D with config: {config_path}")
    inference = Inference(config_path, compile=False)
    
    for key in keys:
        try:
            print(f"[Info] Processing {key}...\n")
            scene_dict = key_scene_dicts[key]
            sam3d_cfg = _get_sam3d_cfg(key, raw_cfg) if raw_cfg else {}
            use_weighted = sam3d_cfg.get("use_weighted", False)
            visualize_weights = sam3d_cfg.get("visualize_weights", False)
            if use_weighted:
                print(f"[Info] [{key}] Weighted inference is ENABLED.")
            if visualize_weights:
                print(f"[Info] [{key}] Weight visualization is ENABLED.")
            objs = load_obj_masks_all_frames(scene_dict["mask"])

            out_dir = output_dir / key / "reconstruction" / "objects"
            out_dir.mkdir(parents=True, exist_ok=True)

            images = load_images_from_scene(scene_dict)  # [N, H, W, 3]
            depths = scene_dict.get("depths", None)  # [N, H, W] or None

            intrinsics = scene_dict["intrinsics"] # [3, 3]
            extrinsics = scene_dict["extrinsics"] # [N, 3, 4] or [N, 4, 4]
        
            object_meta = {}
        
            for idx, (oid, item) in enumerate(objs.items()):
                name = item['name']
                stem = f"{oid}_{name}"
            
                if "ground" in name.lower() or "hand" in name.lower():
                    print(f"[Info] [{key}] Skipping MV-SAM3D generation for {stem}")
                    continue

                view_images = []
                view_masks = []
                view_pointmaps = []
                view_extrinsics = []
            
                first_mask = None
                indice_to_use = [1, 8]
                indice_to_use =  [1, 6, 16, 22, 27, 32]
                indice_to_use =  [0]
                valid_indices = [x for x in indice_to_use if x < len(item['frames'])]
            
                for finfo in [item['frames'][x] for x in valid_indices]:
                    fidx = finfo['frame_idx']
                    if finfo['bbox'][2] == finfo['bbox'][0] or finfo['bbox'][3] == finfo['bbox'][1]:
                        continue
                
                    # save crop just for downstream usage as in original
                    frame_img_pil = Image.fromarray(images[fidx], mode="RGB")
                    frame_png = out_dir / f"{stem}_f{fidx}.png"
                    save_object_png(frame_img_pil, finfo['mask'], frame_png, bbox=finfo['bbox'])
                
                    # MV-SAM3D inputs (full images)
                    view_images.append(images[fidx])
                    view_masks.append((finfo['mask'].astype(np.uint8) * 255))
                
                    # Get pointmap (prefer precomputed, else compute from depth)
                    if "pointmaps" in scene_dict and scene_dict["pointmaps"] is not None:
                        pm = scene_dict["pointmaps"][fidx].copy()  # (3, H, W)
                    elif depths is not None:
                        pm = depth_to_pointmap(depths[fidx], intrinsics)  # (3, H, W)
                    else:
                        pm = None

                    if pm is not None:
                        view_pointmaps.append(pm)
                    view_extrinsics.append(extrinsics[fidx])
                
                    if first_mask is None:
                        first_mask = finfo['mask']
                    
                if len(view_images) == 0:
                    print(f"[Warning] [{key}] No valid views for {stem}, skipping")
                    continue
                
                print(f"[Info] [{key}] Running MV-SAM3D on {len(view_images)} views for {stem}")

                # Save pointmap visualizations as images
                if len(view_pointmaps) > 0:
                    pm_vis_dir = out_dir / f"{stem}_pointmaps"
                    pm_vis_dir.mkdir(parents=True, exist_ok=True)
                    for vi, pm in enumerate(view_pointmaps):
                        # pm shape: (3, H, W) — channels are X, Y, Z
                        pm_hwc = np.transpose(pm, (1, 2, 0))  # (H, W, 3)

                        # XYZ → RGB (normalize each channel to [0, 255])
                        pm_norm = pm_hwc.copy()
                        for ch in range(3):
                            cmin, cmax = pm_norm[:, :, ch].min(), pm_norm[:, :, ch].max()
                            if cmax - cmin > 1e-8:
                                pm_norm[:, :, ch] = (pm_norm[:, :, ch] - cmin) / (cmax - cmin)
                            else:
                                pm_norm[:, :, ch] = 0.0
                        pm_rgb = (pm_norm * 255).astype(np.uint8)
                        Image.fromarray(pm_rgb).save(pm_vis_dir / f"view{vi:02d}_xyz.png")

                        # Depth (Z channel) as viridis colormap
                        z = pm_hwc[:, :, 2]
                        z_min, z_max = z.min(), z.max()
                        z_norm = (z - z_min) / (z_max - z_min + 1e-8)
                        import matplotlib.cm as cm
                        z_color = (cm.viridis(z_norm)[:, :, :3] * 255).astype(np.uint8)
                        Image.fromarray(z_color).save(pm_vis_dir / f"view{vi:02d}_depth.png")

                    print(f"[Info] [{key}] Saved {len(view_pointmaps)} pointmap images to {pm_vis_dir}")

                if use_weighted:
                    weight_source = sam3d_cfg.get("weight_source", "entropy")
                    visibility_callback = None
                    if weight_source in ["visibility", "mixed"]:
                        view_extrinsics_np = np.array(view_extrinsics)
                        def create_visibility_callback(camera_poses_data, tolerance):
                            def visibility_callback_impl(downsampled_coords, num_views, object_pose):
                                from scipy.spatial.transform import Rotation
                            
                                def _to_np(x):
                                    if hasattr(x, 'cpu'):
                                        return x.cpu().numpy()
                                    return np.array(x)
                            
                                obj_scale = _to_np(object_pose.get('scale', [1, 1, 1])).flatten()
                                obj_rotation = _to_np(object_pose.get('rotation', [1, 0, 0, 0])).flatten()
                                obj_translation = _to_np(object_pose.get('translation', [0, 0, 0])).flatten()
                            
                                camera_positions_canonical = []
                                for cam_pose in camera_poses_data:
                                    cam_pos_world = np.array(cam_pose.get('camera_position', [0, 0, 0])).flatten()
                                    R_obj = Rotation.from_quat([obj_rotation[1], obj_rotation[2], 
                                                                obj_rotation[3], obj_rotation[0]]).as_matrix()
                                    cam_pos_canonical = R_obj.T @ (cam_pos_world - obj_translation)
                                    camera_positions_canonical.append(cam_pos_canonical)
                            
                                visibility_matrix = compute_self_occlusion_for_all_views(
                                    latent_coords=downsampled_coords,
                                    camera_positions_canonical=camera_positions_canonical,
                                    scale=float(obj_scale[0]),
                                    grid_size=64,
                                    neighbor_tolerance=tolerance,
                                )
                                vis_matrix = visibility_matrix.T
                                return vis_matrix
                            return visibility_callback_impl
                    
                        camera_poses_for_visibility = convert_da3_extrinsics_to_camera_poses(view_extrinsics_np)
                        self_occlusion_tolerance = sam3d_cfg.get("self_occlusion_tolerance", 4.0)
                        visibility_callback = create_visibility_callback(
                            camera_poses_data=camera_poses_for_visibility,
                            tolerance=self_occlusion_tolerance,
                        )

                    weighting_config = WeightingConfig(
                        use_entropy=True,
                        entropy_alpha=30.0,
                        attention_layer=6,
                        attention_step=0,
                        min_weight=0.001,
                        weight_source=weight_source,
                        visibility_alpha=30.0,
                        weight_combine_mode="average",
                        visibility_weight_ratio=0.5,
                        visibility_callback=visibility_callback,
                    )
                else:
                    weighting_config = None
            
                # Run inference
                result = inference._pipeline.run_multi_view(
                    view_images=view_images,
                    view_masks=view_masks,
                    view_pointmaps=view_pointmaps if len(view_pointmaps) > 0 else None,
                    seed=42,
                    mode="multidiffusion",
                    stage1_inference_steps=50,
                    stage2_inference_steps=25,
                    decode_formats=["mesh", "gaussian"],
                    with_mesh_postprocess=False,
                    with_texture_baking=False,
                    use_vertex_color=True,
                    attention_logger=None,
                    weighting_config=weighting_config,
                    ss_weighting=False,
                    ss_entropy_layer=9,
                    ss_entropy_alpha=30.0,
                    ss_warmup_steps=1,
                )
                weight_manager = result.get("weight_manager") if use_weighted else None

                # ---- Weight & Entropy Visualization ----
                if weight_manager is not None and visualize_weights:
                    print(f"[Info] [{key}] Saving weight visualizations for {stem}...")
                    weights_dir = out_dir / f"{stem}_weights"
                    weights_dir.mkdir(parents=True, exist_ok=True)

                    analysis_data = weight_manager.get_analysis_data()
                    weights_downsampled = analysis_data.get("weights", {})
                    entropy_per_view = analysis_data.get("entropy_per_view", {})
                    downsampled_coords = analysis_data.get("downsampled_coords")

                    # Generate matplotlib visualizations
                    try:
                        import matplotlib
                        matplotlib.use('Agg')
                        import matplotlib.pyplot as plt

                        # Weight distribution histograms (downsampled)
                        if weights_downsampled:
                            fig, axes = plt.subplots(1, len(weights_downsampled), figsize=(4 * len(weights_downsampled), 4))
                            if len(weights_downsampled) == 1:
                                axes = [axes]
                            for ax, (view_idx, w) in zip(axes, sorted(weights_downsampled.items())):
                                w_np = w.cpu().numpy()
                                ax.hist(w_np, bins=50, alpha=0.7, edgecolor='black')
                                ax.set_xlabel('Weight')
                                ax.set_ylabel('Count')
                                ax.set_title(f'View {view_idx}\nmean={w_np.mean():.4f}, std={w_np.std():.4f}')
                            plt.tight_layout()
                            plt.savefig(weights_dir / 'weight_distribution.png', dpi=150)
                            plt.close()

                        # Entropy distribution histograms
                        if entropy_per_view:
                            fig, axes = plt.subplots(1, len(entropy_per_view), figsize=(4 * len(entropy_per_view), 4))
                            if len(entropy_per_view) == 1:
                                axes = [axes]
                            for ax, (view_idx, e) in zip(axes, sorted(entropy_per_view.items())):
                                e_np = e.cpu().numpy()
                                ax.hist(e_np, bins=50, alpha=0.7, edgecolor='black', color='orange')
                                ax.set_xlabel('Entropy')
                                ax.set_ylabel('Count')
                                ax.set_title(f'View {view_idx}\nmean={e_np.mean():.4f}, std={e_np.std():.4f}')
                            plt.tight_layout()
                            plt.savefig(weights_dir / 'entropy_distribution.png', dpi=150)
                            plt.close()

                        # 3D weight visualization with downsampled coords
                        if downsampled_coords is not None and weights_downsampled:
                            coords_np = downsampled_coords.cpu().numpy()
                            x, y, z = coords_np[:, 1], coords_np[:, 2], coords_np[:, 3]
                            x = (x - x.min()) / (x.max() - x.min() + 1e-6)
                            y = (y - y.min()) / (y.max() - y.min() + 1e-6)
                            z = (z - z.min()) / (z.max() - z.min() + 1e-6)

                            for view_idx, w in sorted(weights_downsampled.items()):
                                w_np = w.cpu().numpy()
                                vmin, vmax = np.percentile(w_np, [2, 98])
                                w_norm = np.clip((w_np - vmin) / (vmax - vmin + 1e-6), 0, 1)
                                order = np.argsort(z)

                                fig = plt.figure(figsize=(10, 8))
                                ax = fig.add_subplot(111, projection='3d')
                                scatter = ax.scatter(
                                    x[order], y[order], z[order],
                                    c=w_norm[order], cmap='viridis', s=2, alpha=0.6,
                                )
                                ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
                                ax.set_title(f'View {view_idx} Weight ({len(w_np)} pts)')
                                plt.colorbar(scatter, ax=ax, shrink=0.6, label='Weight')
                                plt.savefig(weights_dir / f'weight_3d_view{view_idx:02d}.png', dpi=150)
                                plt.close()

                        print(f"[Info] [{key}] Saved visualization PNGs")
                    except ImportError as e:
                        print(f"[Warning] [{key}] Could not generate plots: {e}")

                opt_params_path_str = None
                optimized_glb_path_str = None

                if 'glb' in result and result['glb'] is not None:
                    canonical_glb_path = str(out_dir / f"{stem}.glb")
                    raw_mesh = result['glb']
                    # Bake vertex colors → UV texture so MuJoCo can render it.
                    # MuJoCo ignores vertex colors; it needs a UV-mapped texture in the .mtl.
                    has_vc = (
                        isinstance(raw_mesh, trimesh.Trimesh)
                        and hasattr(raw_mesh.visual, 'vertex_colors')
                        and raw_mesh.visual.vertex_colors is not None
                        and not isinstance(raw_mesh.visual, trimesh.visual.TextureVisuals)
                    )
                    if has_vc:
                        print(f"[Info] [{key}] Baking vertex colors to UV texture for {stem}...")
                        raw_mesh = bake_vertex_colors_to_texture(raw_mesh)
                    raw_mesh.export(canonical_glb_path)
                    print(f"[Info] [{key}] MV-SAM3D reconstruction saved for {stem}")

                    # ---- Pose Optimization (Layout Injection) ----
                    run_pose_opt = sam3d_cfg.get("run_pose_optimization", False)
                    if run_pose_opt and all(k in result for k in ['scale', 'rotation', 'translation']):
                        try:
                            from sam3d_objects.pose_align.pose_optimization import PoseOptimizer
                            print(f"[Info] [{key}] Running Pose Optimization for {stem}")

                            # Build target point cloud from all frames
                            target_points_list = []
                            for finfo in item['frames']:
                                fidx_val = finfo['frame_idx']
                                v_mask = finfo['mask']
                                v_pm = depth_to_pointmap(depths[fidx_val], intrinsics)  # (3, H, W)
                                v_pm_hwc = np.transpose(v_pm, (1, 2, 0))  # (H, W, 3)
                                valid_pts_cam = v_pm_hwc[v_mask]
                                if len(valid_pts_cam) == 0:
                                    continue
                                ext = extrinsics[fidx_val]
                                if ext.shape == (3, 4):
                                    w2c = np.eye(4)
                                    w2c[:3, :4] = ext
                                else:
                                    w2c = ext
                                c2w = np.linalg.inv(w2c)
                                pts_homo = np.hstack((valid_pts_cam, np.ones((len(valid_pts_cam), 1))))
                                pts_world = (c2w @ pts_homo.T).T[:, :3]
                                target_points_list.append(pts_world)

                            if len(target_points_list) > 0:
                                target_points = np.vstack(target_points_list)
                                if len(target_points) > 100000:
                                    indices = np.random.choice(len(target_points), 100000, replace=False)
                                    target_points = target_points[indices]

                                initial_pose = {
                                    'scale': result['scale'].cpu().numpy() if torch.is_tensor(result['scale']) else result['scale'],
                                    'rotation': result['rotation'].cpu().numpy() if torch.is_tensor(result['rotation']) else result['rotation'],
                                    'translation': result['translation'].cpu().numpy() if torch.is_tensor(result['translation']) else result['translation'],
                                }

                                optimizer = PoseOptimizer(
                                    canonical_mesh_path=canonical_glb_path,
                                    initial_pose=initial_pose,
                                    target_points=target_points,
                                    alignment_matrix=np.eye(4),
                                    device="cuda",
                                    optimize_scale=sam3d_cfg.get("pose_opt_optimize_scale", False),
                                )
                                opt_history = optimizer.optimize(
                                    num_iterations=sam3d_cfg.get("pose_opt_iterations", 300),
                                    lr=sam3d_cfg.get("pose_opt_lr", 0.01),
                                    early_stopping=True,
                                    patience=50,
                                )
                                final_pose = optimizer.get_optimized_pose()

                                # Save optimized params
                                pose_opt_dir = out_dir / "pose_optimization"
                                pose_opt_dir.mkdir(parents=True, exist_ok=True)
                                opt_params_path = pose_opt_dir / f"{stem}_optimized_params.npz"
                                np.savez(opt_params_path,
                                         scale=final_pose['scale'],
                                         rotation=final_pose['rotation'],
                                         translation=final_pose['translation'])
                                opt_params_path_str = str(opt_params_path)

                                # Copy canonical GLB as the pose-optimized GLB
                                import shutil
                                optimized_glb_path = out_dir / f"{stem}_pose_optimized.glb"
                                shutil.copy2(canonical_glb_path, str(optimized_glb_path))
                                optimized_glb_path_str = str(optimized_glb_path)
                                print(f"[Info] [{key}] Pose Optimization complete for {stem}")
                            else:
                                print(f"[Warning] [{key}] No valid target points for pose optimization of {stem}")
                        except Exception as e:
                            print(f"[Error] [{key}] Pose optimization failed for {stem}: {e}")
                            import traceback
                            traceback.print_exc()
                else:
                    print(f"[Error] [{key}] MV-SAM3D failed to return a mesh for {stem}")

                # update scene_dict & save mask
                mask_png = out_dir / f"{stem}_mask.jpg"
                Image.fromarray(first_mask.astype(np.uint8) * 255).save(mask_png)

                object_meta[oid] = {
                    "oid": oid,
                    "name": name,
                    "glb": str(out_dir / f"{stem}.glb"),
                    "mask": first_mask,
                }
                if opt_params_path_str:
                    object_meta[oid]["optimized_params"] = opt_params_path_str
                if optimized_glb_path_str:
                    object_meta[oid]["pose_optimized_glb"] = optimized_glb_path_str

            scene_dict["objects"] = object_meta
            key_scene_dicts[key] = scene_dict
            scene_dir = base_dir / f'outputs/{key}/scene'
            scene_dir.mkdir(parents=True, exist_ok=True)
            with open(scene_dir / 'scene.pkl', 'wb') as f:
                pickle.dump(scene_dict, f)

            print(f"[Info] [{key}] scene_dict updated.")

        except Exception as e:
            print(f"[Error] Failed to process {key} in object_mesh_generation_sam3d.py: {e}")
            import traceback
            traceback.print_exc()
    return key_scene_dicts

if __name__ == "__main__":
    base_dir = Path.cwd()
    sys.path.append(str(base_dir))

    # Ensure repo root is importable for openreal2sim.utils
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    parser = argparse.ArgumentParser(
        description="OpenReal2Sim — object mesh generation with MV-SAM3D."
    )
    # ── Config-file-based args (original) ────────────────────────────────────
    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="Path to YAML config file (config-mode only)")
    # ── NPZ-based args (new) ─────────────────────────────────────────────────
    parser.add_argument("--input-npz", type=str, default=None, metavar="PATH",
                        help="Path to a single .npz scene file.")
    parser.add_argument("--input-dir", type=str, default=None, metavar="DIR",
                        help="Directory containing .npz scene files (multi-scene).")
    parser.add_argument("--output-dir", type=str, default=None, metavar="DIR",
                        help="External output root (per-scene symlinks created automatically).")
    parser.add_argument("--gpu", type=str, default="0", help="GPU index (default: 0)")
    args = parser.parse_args()

    from openreal2sim.preprocess.utils.compose_config import compose_configs

    if args.input_npz or args.input_dir:
        # ── NPZ-based path ────────────────────────────────────────────────
        from openreal2sim.utils.npz_io import setup_keys_from_npz_args
        keys, cfg = setup_keys_from_npz_args(
            input_npz=args.input_npz,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            gpu=args.gpu,
            repo_root=_REPO_ROOT,
        )
    else:
        # ── Config-file-based path (original) ────────────────────────────
        cfg_path = base_dir / args.config
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)
        keys = cfg["keys"]

    key_cfgs = {key: compose_configs(key, cfg) for key in keys}
    key_scene_dicts = {}
    for key in keys:
        try:
            scene_pkl = base_dir / f"outputs/{key}/scene/scene.pkl"
            with open(scene_pkl, "rb") as f:
                key_scene_dicts[key] = pickle.load(f)

        except Exception as e:
            print(f"[Error] Failed to process {key} in object_mesh_generation_sam3d.py: {e}")
            import traceback
            traceback.print_exc()
    object_mesh_generation_sam3d(keys, key_scene_dicts, key_cfgs, raw_cfg=cfg)

