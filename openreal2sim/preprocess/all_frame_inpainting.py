#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch object removal and background inpainting with ObjectClear on ALL frames of each key.
Inputs:
    - outputs/{key_name}/scene/scene.pkl (must contain "mask" key with propagated masks for all frames)
Outputs:
    - outputs/{key_name}/scene/scene.pkl (updated with a "recon" key containing per-frame inpainting results)
    - outputs/{key_name}/reconstruction/background.jpg (inpainted background image for frame 0, backward compat)
    - outputs/{key_name}/reconstruction/foreground.jpg (copy of frame 0, backward compat)
    - outputs/{key_name}/reconstruction/object_mask.jpg (object mask for frame 0, backward compat)
    - outputs/{key_name}/reconstruction/ground_mask.jpg (ground mask for frame 0, backward compat)
    - outputs/{key_name}/reconstruction/backgrounds/frame_{i:05d}.jpg (inpainted image per frame)
    - outputs/{key_name}/reconstruction/object_masks/frame_{i:05d}.jpg (object mask per frame)
    - outputs/{key_name}/reconstruction/ground_masks/frame_{i:05d}.jpg (ground mask per frame, if available)
Note:
    - added keys in "recon": "backgrounds", "ground_masks", "object_masks"
      and backward-compat single-frame keys: "background", "foreground", "ground_mask", "object_mask"
    - Original images in scene.pkl["images"] are kept UNCHANGED.
"""


import os
import sys
import torch
from pathlib import Path
from PIL import Image
import numpy as np
import pickle
import cv2
import yaml

# Lazy-loading helper for images stored in NPZ rather than scene.pkl
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from openreal2sim.utils.npz_io import load_images_from_scene

# ---------------- basic paths ----------------
base_dir = Path.cwd()
repo_dir = str(base_dir / 'third_party/ObjectClear')
sys.path.append(repo_dir)

from objectclear.pipelines import ObjectClearPipeline
from objectclear.utils import resize_by_short_side

def dilate_mask(mask, kernel_size=3):
    return cv2.dilate(mask, np.ones((kernel_size, kernel_size), np.uint8), iterations=1)

def dilate_bool_mask(binary_mask: np.ndarray, pixels: int = 4, shape: str = "ellipse") -> np.ndarray:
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

def _build_masks_for_frame(mask_dict, frame_id):
    """Build combined object mask and ground mask for a single frame from mask_dict."""
    frame_objs = mask_dict.get(frame_id, {})
    mask_accum = None
    ground_accum = None

    for oid, obj in frame_objs.items():
        name = obj["name"].lower()
        mask = obj["mask"]  # bool array

        if "ground" not in name:
            if mask_accum is None:
                mask_accum = np.zeros_like(mask, dtype=bool)
            mask_accum |= mask
        else:
            if ground_accum is None:
                ground_accum = np.zeros_like(mask, dtype=bool)
            ground_accum |= mask

    return mask_accum, ground_accum


def all_frame_inpainting(
    config_file: str = "config/config.yaml",
    key_name: str = None,
    cfg_dict: dict = None,
):
    """Run ObjectClear inpainting on all frames for each key.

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

    from utils.compose_config import compose_configs

    if key_name is not None:
        keys = [key_name]
    else:
        keys = [k for k in cfg["keys"]]

    key_cfgs = {key: compose_configs(key, cfg) for key in keys}

    # Load scene dicts
    key_scene_dicts = {}
    for key in keys:
        try:
            scene_pkl = base_dir / f'outputs/{key}/scene/scene.pkl'
            with open(scene_pkl, 'rb') as f:
                key_scene_dicts[key] = pickle.load(f)

        except Exception as e:
            print(f"[Error] Failed to process {key} in all_frame_inpainting.py: {e}")
            import traceback
            traceback.print_exc()
    # Hyperparameters
    USE_FP16 = True
    SEED = 300000
    NUM_STEPS = 20
    STRENGTH = 1.0
    GUIDANCE_SCALE = 2.5

    # Set up ObjectClear pipeline once
    torch_dtype = torch.float16 if USE_FP16 else torch.float32
    variant = "fp16" if USE_FP16 else None
    gpu_id = key_cfgs[keys[0]]["gpu"]  # it has to be running on the same GPU
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    generator = torch.Generator(device=device).manual_seed(SEED)
    pipe = ObjectClearPipeline.from_pretrained_with_custom_modules(
        "jixin0101/ObjectClear",
        torch_dtype=torch_dtype,
        apply_attention_guided_fusion=True,
        cache_dir=None,
        variant=variant,
    ).to(device)

    for key in keys:
        try:
            scene_dict = key_scene_dicts[key]
            images = load_images_from_scene(scene_dict)  # [N, H, W, 3], uint8
            n_frames = scene_dict.get("n_frames", images.shape[0])


            recon_dir = base_dir / f'outputs/{key}/reconstruction'
            recon_dir.mkdir(parents=True, exist_ok=True)
            bg_dir = recon_dir / 'backgrounds'
            obj_mask_dir = recon_dir / 'object_masks'
            gnd_mask_dir = recon_dir / 'ground_masks'
            bg_dir.mkdir(parents=True, exist_ok=True)
            obj_mask_dir.mkdir(parents=True, exist_ok=True)
            gnd_mask_dir.mkdir(parents=True, exist_ok=True)

            # ---------- check masks ----------
            mask_dict = scene_dict.get("mask", None)
            if mask_dict is None:
                print(f'[Error] No masks found in {key}/scene/scene.pkl, '
                      f'please run segmentation_annotator + mask_propagation first!')
                continue

            # Per-frame inpainting results
            all_backgrounds = []
            all_object_masks = []
            all_ground_masks = []

            for frame_id in range(n_frames):
                print(f'[{key}] Processing frame {frame_id + 1}/{n_frames}')

                input_image = images[frame_id]  # H x W x 3, uint8
                pil_image = Image.fromarray(input_image)

                # Build masks for this frame
                mask_accum, ground_accum = _build_masks_for_frame(mask_dict, frame_id)

                if mask_accum is None:
                    print(f'[Warning] [{key}] No object mask found for frame {frame_id}, skipping inpainting.')
                    all_backgrounds.append(np.ascontiguousarray(input_image))
                    all_object_masks.append(None)
                    all_ground_masks.append(ground_accum)
                    continue

                # Save frame-level mask images
                cv2.imwrite(str(obj_mask_dir / f'frame_{frame_id:05d}.jpg'), (mask_accum.astype(np.uint8)) * 255)

                if ground_accum is not None:
                    cv2.imwrite(str(gnd_mask_dir / f'frame_{frame_id:05d}.jpg'), (ground_accum.astype(np.uint8)) * 255)

                # Run ObjectClear
                image_for_model = pil_image.copy()
                image_for_model = resize_by_short_side(image_for_model, 512, resample=Image.BICUBIC)
                mask_dilated = dilate_mask(mask_accum.astype(np.uint8) * 255, kernel_size=10)
                mask_pil = Image.fromarray(mask_dilated)
                mask_pil = resize_by_short_side(mask_pil, 512, resample=Image.NEAREST)

                w, h = image_for_model.size

                result = pipe(
                    prompt="remove the instance of object",
                    image=image_for_model,
                    mask_image=mask_pil,
                    generator=generator,
                    num_inference_steps=NUM_STEPS,
                    strength=STRENGTH,
                    guidance_scale=GUIDANCE_SCALE,
                    height=h,
                    width=w,
                    return_attn_map=False,
                )

                fused_img_pil = result.images[0]
                fused_img_pil = fused_img_pil.resize(pil_image.size)

                # Save inpainted frame in backgrounds subfolder
                fused_img_pil.save(str(bg_dir / f'frame_{frame_id:05d}.jpg'))

                fused_img_np = np.array(fused_img_pil, dtype=np.uint8)
                all_backgrounds.append(np.ascontiguousarray(fused_img_np))
                all_object_masks.append(mask_accum)
                all_ground_masks.append(ground_accum)

                # --- Generate and save per-object semi-inpainted images ---
                if key_cfgs[key].get("use_per_obj_recon", False):
                    bg_per_obj_dir = recon_dir / 'backgrounds_per_obj'
                    bg_per_obj_dir.mkdir(parents=True, exist_ok=True)
                
                    frame_objs = mask_dict.get(frame_id, {})
                    for oid, obj in frame_objs.items():
                        name = obj["name"].lower()
                        if "ground" in name:
                            continue
                    
                        print(f'[{key}] Inpainting object {oid}: {name} out of frame {frame_id}')
                    
                        # Single object mask
                        obj_dilate_pixels = key_cfgs[key].get("obj_dilate_pixels", 4)
                        single_obj_mask = dilate_bool_mask(obj["mask"], pixels=obj_dilate_pixels, shape="ellipse")
                    
                        mask_pil_obj = Image.fromarray((single_obj_mask.astype(np.uint8) * 255))
                        mask_pil_obj = resize_by_short_side(mask_pil_obj, 512, resample=Image.NEAREST)
                    
                        result_obj = pipe(
                            prompt="remove the instance of object",
                            image=image_for_model,
                            mask_image=mask_pil_obj,
                            generator=generator,
                            num_inference_steps=NUM_STEPS,
                            strength=STRENGTH,
                            guidance_scale=GUIDANCE_SCALE,
                            height=h,
                            width=w,
                            return_attn_map=False,
                        )
                    
                        img_for_moge = result_obj.images[0]
                        img_for_moge = img_for_moge.resize(pil_image.size)
                    
                        # Save
                        per_obj_path = bg_per_obj_dir / f'frame_{frame_id:05d}_{oid}_{name}.jpg'
                        img_for_moge.save(str(per_obj_path))
            # ---------- backward-compat single-frame outputs (frame 0) ----------
            # Save foreground.jpg (original frame 0)
            Image.fromarray(images[0]).save(recon_dir / "foreground.jpg", format="JPEG", quality=100)
            # Save background.jpg (inpainted frame 0)
            Image.fromarray(all_backgrounds[0]).save(recon_dir / "background.jpg", format="JPEG", quality=100)
            # Save object_mask.jpg and ground_mask.jpg for frame 0
            if all_object_masks[0] is not None:
                cv2.imwrite(str(recon_dir / 'object_mask.jpg'), (all_object_masks[0].astype(np.uint8)) * 255)
            if all_ground_masks[0] is not None:
                cv2.imwrite(str(recon_dir / 'ground_mask.jpg'), (all_ground_masks[0].astype(np.uint8)) * 255)
            else:
                print(f'[Warning] No ground mask found for frame 0 in {key}/scene/scene.pkl! '
                      f'This may affect gravity alignment later.')

            # ---------- save in scene_dict ----------
            if "recon" not in scene_dict:
                scene_dict["recon"] = {}

            # Per-frame data (new)
            scene_dict["recon"]["backgrounds"] = all_backgrounds    # list of H x W x 3, uint8
            scene_dict["recon"]["ground_masks"] = all_ground_masks  # list of H x W, bool or None
            scene_dict["recon"]["object_masks"] = all_object_masks  # list of H x W, bool or None

            # Backward-compat single-frame data (frame 0)
            scene_dict["recon"]["background"] = all_backgrounds[0]
            scene_dict["recon"]["foreground"] = np.ascontiguousarray(np.array(images[0], dtype=np.uint8))
            scene_dict["recon"]["ground_mask"] = all_ground_masks[0]
            scene_dict["recon"]["object_mask"] = all_object_masks[0]

            key_scene_dicts[key] = scene_dict
            with open(base_dir / f'outputs/{key}/scene/scene.pkl', 'wb') as f:
                pickle.dump(scene_dict, f)

            print(f'[Info] All-frame inpainting results saved in {recon_dir}')

        except Exception as e:
            print(f"[Error] Failed to process {key} in all_frame_inpainting.py: {e}")
            import traceback
            traceback.print_exc()
    return key_scene_dicts


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--key_name", type=str, default=None, help="If set, run only this key")
    args = parser.parse_args()
    all_frame_inpainting(args.config, args.key_name)
