#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate textured meshes for each segmented object in the scene.
Extract object crops with alpha-channel from frame-0 & masks,
then feed each crop to Hunyuan3D to get individual 3D assets.
Inputs:
    - outputs/{key_name}/scene/scene.pkl (must contain the "mask" key)
Outputs:
    - outputs/{key_name}/scene/scene.pkl (updated with "objects" key)
    - outputs/{key_name}/reconstruction/objects/{oid}_{name}.glb (object mesh)
    - outputs/{key_name}/reconstruction/objects/{oid}_{name}.png (object masked image)
Note:
    - added key "objects": {
            "oid": {
                "oid":   # object id,
                "name": # object name,
                "glb": # object glb path,
                "mask": # object mask [H, W] boolean array,
            },
            ...
        }
"""

import os, pickle, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

base_dir   = Path.cwd()
output_dir = base_dir / "outputs"
repo_dir   = str(base_dir / 'third_party/Hunyuan3D-2')
sys.path.append(repo_dir)

# --- Switched from Trellis to Hunyuan3D ---
from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline
from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover

# ------------------------------------------------------------------


def save_object_png(orig_img: Image.Image,
                    mask: np.ndarray,
                    out_png: Path,
                    bbox=None,
                    margin: int = 5):
    """
    Save cropped RGBA PNG for one object.

    orig_img : PIL RGB
    mask     : (H,W) bool
    bbox     : (x1,y1,x2,y2)  if None, compute from mask
    margin   : extend bbox by N pixels on each side
    """
    h, w = mask.shape
    if bbox is None:
        ys, xs = np.where(mask)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    else:
        x1, y1, x2, y2 = map(int, bbox)

    # expand bbox
    x1 -= margin; y1 -= margin; x2 += margin; y2 += margin
    # clamp to image bounds
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w - 1), min(y2, h - 1)

    crop_rgb = orig_img.crop((x1, y1, x2 + 1, y2 + 1)).convert("RGBA")
    crop_mask = mask[y1:y2 + 1, x1:x2 + 1]

    alpha = np.zeros((*crop_mask.shape, 1), np.uint8)
    alpha[crop_mask] = 255
    crop_rgb.putalpha(Image.fromarray(alpha.squeeze(), mode="L"))

    # upscale if the short side < 128
    short_side = min(crop_rgb.width, crop_rgb.height)
    if short_side < 128:
        scale = 128 / short_side
        new_w = int(round(crop_rgb.width * scale))
        new_h = int(round(crop_rgb.height * scale))
        crop_rgb = crop_rgb.resize((new_w, new_h), Image.LANCZOS)

    crop_rgb.save(out_png)


def load_obj_masks_all_frames(data: dict):
    """
    Collect objects across ALL frames.
    Returns:
        dict  {oid: {'oid': oid, 'name': name,
                     'frames': [{'frame_idx': int, 'mask': array, 'bbox': tuple}, ...]}}
    Filter out names: 'ground' / 'hand' / 'robot'
    """
    objs = {}  # oid -> info
    for frame_idx in sorted(data.keys()):
        frame_objs = data[frame_idx]
        for oid, item in frame_objs.items():
            lbl = item["name"]
            if lbl in ("ground", "hand", "robot"):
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

# ------------------------------------------------------------------
def object_mesh_generation(keys, key_scene_dicts, key_cfgs):

    # Init Hunyuan3D pipelines once; reuse for all keys
    pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        'tencent/Hunyuan3D-2', subfolder='hunyuan3d-dit-v2-0-turbo'
    )
    pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(
        'tencent/Hunyuan3D-2', subfolder='hunyuan3d-paint-v2-0'
    )
    rembg = BackgroundRemover()

    for key in keys:
        try:
            print(f"[Info] Processing {key}...\n")
            scene_dict = key_scene_dicts[key]
            key_cfg = key_cfgs[key]
            objs = load_obj_masks_all_frames(scene_dict["mask"])

            out_dir = output_dir / key / "reconstruction" / "objects"
            out_dir.mkdir(parents=True, exist_ok=True)

            images = scene_dict["images"]  # [N, H, W, 3]

            object_meta = {}
            # generate object mesh for each object using ALL frames
            for idx, (oid, item) in enumerate(objs.items()):
                name = item['name']
                stem = f"{oid}_{name}"

                # 1) save one transparent PNG crop per frame
                all_crops = []
                first_mask = None
                # indice_to_use = [1, 8]
                indice_to_use = [0]
                for finfo in [item['frames'][x] for x in indice_to_use]:
                    fidx = finfo['frame_idx']
                    if finfo['bbox'][2] == finfo['bbox'][0] or finfo['bbox'][3] == finfo['bbox'][1]:
                        continue
                    frame_img = Image.fromarray(images[fidx], mode="RGB")
                    frame_png = out_dir / f"{stem}_f{fidx}.png"
                    save_object_png(frame_img, finfo['mask'], frame_png, bbox=finfo['bbox'])
                    crop_rgba = Image.open(frame_png).convert("RGBA")
                    all_crops.append(crop_rgba)
                    if first_mask is None:
                        first_mask = finfo['mask']
                print(f"[Info] [{key}] saved {len(all_crops)} crops for {stem}")

                # 2) Hunyuan3D shape + texture (pass all per-frame crops)
                # shape generation
                mesh = pipeline_shapegen(image=all_crops)[0]
                # simplify mesh for much faster texturing
                for cleaner in [FloaterRemover(), DegenerateFaceRemover(), FaceReducer()]:
                    mesh = cleaner(mesh)
                print(f"[Info] [{key}] Hunyuan3D shape done for {stem}")
                # texturing
                mesh = pipeline_texgen(mesh, image=all_crops)
                print(f"[Info] [{key}] Hunyuan3D texture done for {stem}")

                mesh.export(out_dir / f"{stem}.glb")

                # 3) update scene_dict & save mask (use first frame's mask for downstream)
                mask_png = out_dir / f"{stem}_mask.jpg"
                Image.fromarray(first_mask.astype(np.uint8) * 255).save(mask_png)

                object_meta[oid] = {
                    "oid": oid,
                    "name": name,
                    "glb": str(out_dir / f"{stem}.glb"),
                    "mask": first_mask,
                }

                print(f"[Info] [{key}] Hunyuan3D finished for {stem}")

            scene_dict["objects"] = object_meta
            key_scene_dicts[key] = scene_dict
            with open(base_dir / f'outputs/{key}/scene/scene.pkl', 'wb') as f:
                pickle.dump(scene_dict, f)

            print(f"[Info] [{key}] scene_dict updated.")

        except Exception as e:
            print(f"[Error] Failed to process {key} in object_mesh_generation.py: {e}")
            import traceback
            traceback.print_exc()
    return key_scene_dicts

if __name__ == "__main__":
    base_dir = Path.cwd()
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
            print(f"[Error] Failed to process {key} in object_mesh_generation.py: {e}")
            import traceback
            traceback.print_exc()
    object_mesh_generation(keys, key_scene_dicts, key_cfgs)


