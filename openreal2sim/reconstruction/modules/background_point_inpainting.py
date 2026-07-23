#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Complete point-cloud geometry for inpainted background images.
Since the background pixels are inpainted, we also need to inpaint the geomtry in the masked region. 
Inputs:
    - outputs/{key_name}/scene/scene.pkl (must contain a "recon" key containing inpainting results)
Outputs:
    - outputs/{key_name}/scene/scene.pkl (updated with completed point-cloud geometry)
    - outputs/{key_name}/reconstruction/background_points.ply (background complete point cloud)
    - outputs/{key_name}/reconstruction/foreground_points.ply (foreground point cloud)
Note:
    - added keys in "recon": "bg_depth", "fg_depth", "bg_pts", "fg_pts"
"""

import json
from pathlib import Path
from typing import Tuple
import pickle
import cv2
import numpy as np
import open3d as o3d
from sklearn.linear_model import RANSACRegressor
import torch
import tqdm
import yaml

from moge.model.v2 import MoGeModel
from openreal2sim.preprocess.depth_prediction import homography_depth_align


base_dir = Path.cwd()

def dilate_mask(binary_mask: np.ndarray, pixels: int = 4, shape: str = "ellipse") -> np.ndarray:
    """Dilate a boolean mask outward to stabilize boundary pixels near object edges."""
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


def depth_to_points(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    H, W = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    ii, jj = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    z = depth.reshape(-1)
    x = (ii.reshape(-1) - cx) * z / fx
    y = (jj.reshape(-1) - cy) * z / fy
    return np.stack([x, y, z], 1)

def plane_fill(depth0, K, ground, obj):
    H,W=depth0.shape; fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]

    # fit plane on ground region
    pts_ground = depth_to_points(depth0, K)[ground.ravel()]
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(pts_ground)
    plane,_ = pc.segment_plane(distance_threshold=0.01, ransac_n=3, num_iterations=1000)
    a,b,c,d = plane

    # intersect rays with plane inside the object mask
    ys,xs = np.where(obj)
    dx = (xs - cx) / fx; dy = (ys - cy) / fy; dz = np.ones_like(dx)
    denom = a*dx + b*dy + c*dz
    valid = np.abs(denom) > 1e-6
    t = np.full_like(dx, np.nan, dtype=np.float32)
    t[valid] = -d / denom[valid]
    valid &= (t > 0) & np.isfinite(t)
    z_new = t[valid] * dz[valid]

    depth0_filled = depth0.copy()
    depth0_filled[ys[valid], xs[valid]] = np.clip(z_new, 0, depth0.max())
    return depth0_filled


def export_cloud(pts: np.ndarray, colors: np.ndarray, out_path: Path):
    pts = pts.reshape(-1,3)
    colors = colors.reshape(-1,3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out_path), pcd)

def background_point_inpainting(keys, key_scene_dicts, key_cfgs):

    for key in tqdm.tqdm(keys):
        print(f"[Info] Processing {key}...\n")
        scene_dict = key_scene_dicts[key]
        key_cfg = key_cfgs[key]
        recon_dir = base_dir / "outputs" / key / "reconstruction"
        recon_dir.mkdir(parents=True, exist_ok=True)

        if "recon" not in scene_dict:
            print(f"[Warning] [{key}] No 'recon' key found in scene.pkl; run background_pixel_inpainting first.")
            continue
        if "background" not in scene_dict["recon"] or "foreground" not in scene_dict["recon"]:
            print(f"[Warning] [{key}] 'recon' key missing 'background' or 'foreground'; run background_pixel_inpainting first.")
            continue
        if "ground_mask" not in scene_dict["recon"] or "object_mask" not in scene_dict["recon"]:
            print(f"[Warning] [{key}] 'recon' key missing 'ground_mask' or 'object_mask'; run background_pixel_inpainting first.")
            continue

        ground_mask = scene_dict["recon"]["ground_mask"]  # H x W, bool
        object_mask   = scene_dict["recon"]["object_mask"]  # H x W, bool
         # dilate the masks a bit more to remove boundary outliers
        object_mask = dilate_mask(object_mask, pixels=key_cfg["obj_dilate_pixels"], shape="ellipse") 
        ground_mask = dilate_mask(ground_mask, pixels=key_cfg["ground_dilate_pixels"], shape="ellipse")
        fg_img = scene_dict["recon"]["foreground"]  # H x W x 3, uint8
        bg_img = scene_dict["recon"]["background"]  # H x W x 3, uint8
        K      = scene_dict["intrinsics"].astype(np.float32)  # 3 x 3, float32

        ref_frame = key_cfg["frame_to_reconstruct"]
        depth0 = scene_dict["depths"][ref_frame]  # H x W, float32
        H, W = depth0.shape
        N = scene_dict["n_frames"]
        extrinsics = scene_dict["extrinsics"]  # (N, 4, 4)
        T_ref = extrinsics[ref_frame]  # reference camera-to-world

        # ── Per-frame mask lookup from mask_dict ──
        mask_dict = scene_dict.get("mask", {})

        def get_object_mask_for_frame(frame_idx):
            """Build a combined object mask for a given frame from the mask dict."""
            frame_objs = mask_dict.get(frame_idx, {})
            accum = np.zeros((H, W), dtype=bool)
            for oid, obj in frame_objs.items():
                name = obj["name"].lower()
                if "ground" not in name:
                    accum |= obj["mask"]
            return dilate_mask(accum, pixels=key_cfg["obj_dilate_pixels"], shape="ellipse")

        # ── Multi-frame point cloud fusion ──
        voxel_size = key_cfg.get("bg_voxel_size", 0.005)
        all_pts = []
        all_colors = []


        frames_to_use = [0]
        for i in frames_to_use:
            depth_bg = scene_dict["bg_depths"][i]   # depth from bg-inpainted image
            img_i = scene_dict["recon"]["backgrounds"][i]
            obj_mask_i = get_object_mask_for_frame(i)
            depth_orig = scene_dict["depths"][i]     # original depth
            # For the reference frame, use the inpainted background image and
            # fill the object region's depth (plane or moge).
            '''if i == ref_frame:
                completion_mode = key_cfg["bg_completion_mode"]
                if completion_mode == "plane":
                    depth_bg = plane_fill(depth_orig, K, ground_mask, obj_mask_i)
                else:
                    depth_bg = depth_orig.copy()
                    
                    frame_objs = mask_dict.get(ref_frame, {})
                    per_obj_bg_depths = scene_dict.get("recon", {}).get("per_obj_bg_depths", {}).get(ref_frame, {})
                    
                    if not per_obj_bg_depths:
                        print(f"[Warning] [{key}] No pre-computed per-object bg depths found for frame {ref_frame}")
                        
                    for oid, obj in frame_objs.items():
                        name = obj["name"].lower()
                        if "ground" in name:
                            continue
                            
                        # Single object mask
                        single_obj_mask = dilate_mask(obj["mask"], pixels=key_cfg["obj_dilate_pixels"], shape="ellipse")
                        
                        if oid in per_obj_bg_depths:
                            depth_align = per_obj_bg_depths[oid]
                            depth_bg[single_obj_mask] = depth_align[single_obj_mask]
                        else:
                            print(f"[Warning] [{key}] No aligned depth found for obj {oid} '{name}'")'''

            #depth_bg = scene_dict["depths"][i]   # depth from bg-inpainted image
            #img_i = scene_dict["images"][i]

            # Unproject to camera-i local 3D
            pts_cam_i = depth_to_points(depth_bg, K)  # (H*W, 3)
            colors_i = img_i.reshape(-1, 3) / 255.0

            # Mask out object pixels (keep only background)
            '''if i != ref_frame:
                bg_mask_i = ~obj_mask_i.ravel()
                pts_cam_i = pts_cam_i[bg_mask_i]
                colors_i = colors_i[bg_mask_i]'''

            # Transform: cam_i → world → cam_ref
            T_cam_i = extrinsics[i]  # cam_i to world
            T_ref_from_i = np.linalg.inv(T_ref) @ T_cam_i  # 4x4
            R = T_ref_from_i[:3, :3].astype(np.float32)
            t = T_ref_from_i[:3, 3].astype(np.float32)
            pts_in_ref = (pts_cam_i @ R.T) + t  # (M, 3)

            all_pts.append(pts_in_ref)
            all_colors.append(colors_i)

        merged_pts = np.concatenate(all_pts, axis=0)
        merged_colors = np.concatenate(all_colors, axis=0)

        # Remove invalid points
        valid = np.all(np.isfinite(merged_pts), axis=1) & (merged_pts[:, 2] > 0)
        merged_pts = merged_pts[valid]
        merged_colors = merged_colors[valid]

        # Voxel downsample
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(merged_pts)
        pcd.colors = o3d.utility.Vector3dVector(merged_colors)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        print(f'After voxel downsample: {len(pcd.points)} points')

        # Aggressive: more neighbors, tighter std_ratio, then radius outlier removal
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.0)
        print(f'After statistical outlier removal: {len(pcd.points)} points')

        pcd, _ = pcd.remove_radius_outlier(nb_points=10, radius=0.05)
        print(f'After radius outlier removal: {len(pcd.points)} points')

        bg_pts = np.asarray(pcd.points, dtype=np.float32)
        bg_colors = np.asarray(pcd.colors, dtype=np.float32)
        bg_color_pts = np.concatenate([bg_pts, bg_colors], axis=-1)  # (M, 6)

        if len(frames_to_use) == 1:
            bg_color_pts = depth_to_points(depth_bg, K)
            bg_colors = bg_img.reshape(-1,3) / 255.
            bg_color_pts = np.concatenate([bg_color_pts.reshape(H,W,3), bg_colors.reshape(H,W,3)], -1)

        # Foreground point cloud (reference frame only, unchanged)
        # fg_pts = depth_to_points(depth0, K)
        # fg_colors = fg_img.reshape(-1, 3) / 255.
        # fg_color_pts = np.concatenate([fg_pts.reshape(H, W, 3), fg_colors.reshape(H, W, 3)], -1)
        
        # ── Extended: Multi-frame foreground point cloud ──
        all_fg_pts = []
        all_fg_colors = []
        
        def get_ground_mask_for_frame(frame_idx):
            frame_objs = mask_dict.get(frame_idx, {})
            accum = np.zeros((H, W), dtype=bool)
            for oid, obj in frame_objs.items():
                name = obj["name"].lower()
                if "ground" in name:
                    accum |= obj["mask"]
            if not np.any(accum):
                return ground_mask
            return dilate_mask(accum, pixels=key_cfg.get("ground_dilate_pixels", 0), shape="ellipse")

        for i in frames_to_use:
            depth_i = scene_dict["depths"][i]
            bg_depth_i = scene_dict["bg_depths"][i]
            img_i = scene_dict["images"][i]
            
            ground_mask_i = get_ground_mask_for_frame(i)
            depth_i_aligned = homography_depth_align(depth_i, bg_depth_i, ground_mask_i)
            
            pts_cam_i = depth_to_points(depth_i_aligned, K)
            colors_i = img_i.reshape(-1, 3) / 255.0

            T_cam_i = extrinsics[i]
            T_ref_from_i = np.linalg.inv(T_ref) @ T_cam_i
            R = T_ref_from_i[:3, :3].astype(np.float32)
            t = T_ref_from_i[:3, 3].astype(np.float32)
            pts_in_ref = (pts_cam_i @ R.T) + t

            all_fg_pts.append(pts_in_ref)
            all_fg_colors.append(colors_i)

        merged_fg_pts = np.concatenate(all_fg_pts, axis=0)
        merged_fg_colors = np.concatenate(all_fg_colors, axis=0)
            
        valid_fg = np.all(np.isfinite(merged_fg_pts), axis=1) & (merged_fg_pts[:, 2] > 0)
        merged_fg_pts = merged_fg_pts[valid_fg]
        merged_fg_colors = merged_fg_colors[valid_fg]

        pcd_fg = o3d.geometry.PointCloud()
        pcd_fg.points = o3d.utility.Vector3dVector(merged_fg_pts)
        pcd_fg.colors = o3d.utility.Vector3dVector(merged_fg_colors)
        pcd_fg = pcd_fg.voxel_down_sample(voxel_size=voxel_size)
        pcd_fg, _ = pcd_fg.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.0)
        pcd_fg, _ = pcd_fg.remove_radius_outlier(nb_points=10, radius=0.05)

        fg_pts = np.asarray(pcd_fg.points, dtype=np.float32)
        fg_colors = np.asarray(pcd_fg.colors, dtype=np.float32)
        fg_color_pts = np.concatenate([fg_pts, fg_colors], axis=-1)  # (M, 6)

        # Store results
        scene_dict["recon"]["bg_depth"] = depth_bg.astype(np.float32)  # ref frame depth (for compat)
        scene_dict["recon"]["fg_depth"] = depth0.astype(np.float32)
        scene_dict["recon"]["bg_pts"] = bg_color_pts.astype(np.float32)  # (M, 6) xyzrgb, unstructured
        scene_dict["recon"]["fg_pts"] = fg_color_pts.astype(np.float32)  # (M, 6) xyzrgb unstructured
        key_scene_dicts[key] = scene_dict
        with open(base_dir / f'outputs/{key}/scene/scene.pkl', 'wb') as f:
            pickle.dump(scene_dict, f)

        # exports
        export_cloud(fg_pts, fg_colors, recon_dir / "foreground_points.ply")
        export_cloud(bg_pts, bg_colors, recon_dir / "background_points.ply")
        print(f"[Info] [{key}] multi-frame geometry inpainting done.\n")
    return key_scene_dicts

if __name__ == "__main__":
    cfg_path = base_dir / "config" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.open("r"))
    keys = cfg["keys"]
    from utils.compose_config import compose_configs
    key_cfgs = {key: compose_configs(key, cfg) for key in keys}
    key_scene_dicts = {}
    for key in keys:
        try:
            scene_pkl = base_dir / f'outputs/{key}/scene/scene.pkl'
            with open(scene_pkl, 'rb') as f:
                scene_dict = pickle.load(f)
            key_scene_dicts[key] = scene_dict
        except Exception as e:
            print(f"[Error] Failed to process {key} in background_point_inpainting.py: {e}")
            import traceback
            traceback.print_exc()
    background_point_inpainting(keys, key_scene_dicts, key_cfgs)
