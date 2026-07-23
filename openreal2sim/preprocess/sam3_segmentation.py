#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM3 Segmentation – automated headless segmentation stage.

Uses the SAM3 video predictor to detect objects via text prompts on a
seed frame and propagate masks across all frames.

Inputs:
    - outputs/{key}/images/frame_00000.jpg, frame_00001.jpg, ...  (from image_extraction)
    - outputs/{key}/scene/scene.pkl

Outputs:
    - Adds "mask" key to scene.pkl:
        mask = {
            frame_idx: {
                oid: {"name": str, "bbox": [x1,y1,x2,y2], "mask": (H,W) bool},
                ...
            },
            ...
        }
    - outputs/{key}/annotated_images/  (visualization frames)

Config keys:
    segmentation_prompt: str
        Comma-separated text prompts; one SAM3 session per prompt.
    segmentation_points: list of dicts [{label: str, points: [[nx, ny], ...]}]
        Each point group runs ONE session shared across all points.
        Per iteration: the selected point is positive (label 1) and all
        others in the group are negative (label 0). One named object
        (label_0, label_1, …) is created per point and propagated.
    segmentation_frame_idx: int
        Which frame to run initial detection / prompting on.
    sam3_det_nms_thresh: float   (optional) override model.det_nms_thresh
    sam3_new_det_thresh: float   (optional) override model.new_det_thresh
    sam3_score_thresh: float     (optional) override model.score_threshold_detection
"""

import argparse
import pickle
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
import yaml

from utils.compose_config import compose_configs

# ────────── paths ──────────
ROOT = Path.cwd()
OUT_ROOT = ROOT / "outputs"

# ────────── visualisation helpers ──────────
MASK_ANN = sv.MaskAnnotator()
BOX_ANN = sv.BoxAnnotator()
LABEL_ANN = sv.LabelAnnotator()


def _draw_objects(img: np.ndarray, objs: dict) -> np.ndarray:
    """Annotate *img* with all masks / bboxes / labels in *objs*."""
    if not objs:
        return img
    masks = np.stack([o["mask"] for o in objs.values()])
    xyxy = np.stack([o["bbox"] for o in objs.values()])
    class_ids = np.array(list(objs.keys()))
    det = sv.Detections(xyxy=xyxy, mask=masks, class_id=class_ids)
    img = MASK_ANN.annotate(img, det)
    img = BOX_ANN.annotate(img, det)
    # Skip drawing label text as requested
    return img


def _save_annotated_frames(output_dir: Path, mask_dict: dict, images_dir: Path):
    """Write annotated visualisation images."""
    vis_dir = output_dir / "annotated_images"
    vis_dir.mkdir(parents=True, exist_ok=True)

    def _natural(p: Path):
        return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', p.stem)]

    pics = sorted(
        sum((list(images_dir.glob(f"*.{e}")) for e in ["jpg", "jpeg", "png"]), []),
        key=_natural,
    )
    for idx, pic in enumerate(pics):
        frame = cv2.cvtColor(cv2.imread(str(pic)), cv2.COLOR_BGR2RGB)
        annotated = _draw_objects(frame.copy(), mask_dict.get(idx, {}))
        cv2.imwrite(
            str(vis_dir / f"{idx:06d}.jpg"),
            cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
        )
    print(f"[Info] Saved {len(pics)} annotated frames to {vis_dir}")


# ────────── propagation helper ──────────
def _propagate(predictor, session_id: str, H: int, W: int,
               mask_dict: dict, global_oid: int,
               name_fn) -> int:
    """
    Stream propagation results and merge them into *mask_dict*.
    Returns the updated global_oid counter.
    name_fn(oid_local) -> str  maps local object IDs to a display name.
    """
    prompt_oid_map: dict = {}
    stream = predictor.handle_stream_request(dict(
        type="propagate_in_video",
        session_id=session_id,
    ))
    for prop_response in stream:
        fi = prop_response["frame_index"]
        outputs = prop_response["outputs"]

        obj_ids = outputs.get("out_obj_ids", np.array([], dtype=np.int64))
        binary_masks = outputs.get("out_binary_masks", np.zeros((0, H, W), dtype=bool))
        boxes_xywh = outputs.get("out_boxes_xywh", np.zeros((0, 4), dtype=np.float32))
        texts = outputs.get("out_texts", [""] * len(obj_ids))

        if fi not in mask_dict:
            mask_dict[fi] = {}

        for i, oid in enumerate(obj_ids):
            oid = int(oid)
            if oid not in prompt_oid_map:
                prompt_oid_map[oid] = global_oid
                global_oid += 1
            real_oid = prompt_oid_map[oid]

            mask = binary_masks[i]
            bx, by, bw, bh = boxes_xywh[i]
            bbox = np.array([bx * W, by * H, (bx + bw) * W, (by + bh) * H], dtype=np.float32)
            name = name_fn(oid) if texts[i] == "" else texts[i]

            mask_dict[fi][real_oid] = {
                "name": name,
                "bbox": bbox,
                "mask": mask,
            }
    return global_oid


# ────────── core routine ──────────────────────────────────────────────
def run_sam3_segmentation(key_name: str, cfgs: dict):
    """Run SAM3-based segmentation + propagation for one scene key."""
    output_dir = OUT_ROOT / key_name
    scene_path = output_dir / "scene" / "scene.pkl"
    images_dir = output_dir / "images"

    if not scene_path.is_file():
        raise FileNotFoundError(f"scene.pkl not found: {scene_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    prompt_texts = [p.strip() for p in cfgs.get("segmentation_prompt", "").split(",") if p.strip()]
    # Point prompt groups: [{"label": str, "points": [[nx, ny], ...]}, ...]
    # Each group runs ONE shared session; reset between each point.
    point_groups = cfgs.get("segmentation_points", [])
    frame_idx = cfgs.get("segmentation_frame_idx", 0)

    print(f"[Info] SAM3 segmentation for '{key_name}' with prompts={prompt_texts}, frame_idx={frame_idx}")
    if point_groups:
        print(f"[Info]   + {len(point_groups)} point group(s)")

    # ── 1. Load scene metadata ──
    with open(scene_path, "rb") as f:
        scene_dict = pickle.load(f)
    n_frames = scene_dict["n_frames"]
    H, W = scene_dict["height"], scene_dict["width"]
    print(f"[Info] Scene: {n_frames} frames, {W}x{H}")

    # ── 2. Build SAM3 video predictor ──
    sys.path.insert(0, str(ROOT / "third_party" / "sam3"))
    from sam3.model_builder import build_sam3_video_predictor

    gpu_id = int(cfgs.get("gpu", "0"))
    predictor = build_sam3_video_predictor(gpus_to_use=[gpu_id])

    # Allow custom tuning of SAM3 inference parameters
    if "sam3_det_nms_thresh" in cfgs:
        predictor.model.det_nms_thresh = float(cfgs["sam3_det_nms_thresh"])
        print(f"[Info] Tuning: det_nms_thresh = {predictor.model.det_nms_thresh}")
    if "sam3_new_det_thresh" in cfgs:
        predictor.model.new_det_thresh = float(cfgs["sam3_new_det_thresh"])
        print(f"[Info] Tuning: new_det_thresh = {predictor.model.new_det_thresh}")
    if "sam3_score_thresh" in cfgs:
        predictor.model.score_threshold_detection = float(cfgs["sam3_score_thresh"])
        print(f"[Info] Tuning: score_threshold_detection = {predictor.model.score_threshold_detection}")
    try:
        # ── 3. Start a single session for all prompts ──
        response = predictor.handle_request(dict(
            type="start_session",
            resource_path=str(images_dir),
        ))
        session_id = response["session_id"]
        print(f"[Info] SAM3 session started: {session_id}")

        try:
            mask_dict: dict = {}
            global_oid = 1

            # ─── Text-based prompts ───
            for prompt_text in prompt_texts:
                print(f"\n[Info] Processing text prompt: '{prompt_text}'")
                predictor.handle_request(dict(type="reset_session", session_id=session_id))

                response = predictor.handle_request(dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=frame_idx,
                    text=prompt_text,
                ))
                prompt_outputs = response.get("outputs", {})
                n_detected = len(prompt_outputs.get("out_obj_ids", []))
                print(f"[Info] Detected {n_detected} object(s) on frame {frame_idx}")

                if n_detected == 0:
                    print(f"[Warning] No objects detected for '{prompt_text}', skipping.")
                    continue

                print(f"[Info] Propagating '{prompt_text}'...")
                global_oid = _propagate(
                    predictor, session_id, H, W,
                    mask_dict, global_oid,
                    name_fn=lambda _oid, _t=prompt_text: _t,
                )

            # ─── Point-based prompts ───
            for group in point_groups:
                label = group.get("label", "point_obj")
                
                # Support explicit positive and negative points
                pos_points = group.get("positive_points", group.get("points", []))
                neg_points = group.get("negative_points", [])
                
                if not pos_points and not neg_points:
                    print(f"[Warning] Point group '{label}' has no points, skipping.")
                    continue

                print(f"\n[Info] Processing point group: '{label}' with {len(pos_points)} pos, {len(neg_points)} neg point(s)")

                # Reset so previous point state doesn't bleed over
                predictor.handle_request(dict(type="reset_session", session_id=session_id))

                # Combine: positive points first, then negative ones
                points = pos_points + neg_points
                point_labels = [1] * len(pos_points) + [0] * len(neg_points)
                
                # Initialize the frame cache by running a visual-prompt propagation.
                # add_tracker_new_points requires cached_frame_outputs to be populated
                # for all frames before it can be called. The generator returned by
                # handle_stream_request must be fully consumed (for _ in ...) to actually
                # execute propagate_in_video and fill the cache.
                predictor.handle_request(dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=frame_idx,
                    text="visual",
                ))
                for _ in predictor.handle_stream_request(dict(
                    type="propagate_in_video",
                    session_id=session_id,
                )):
                    pass

                # Add point prompt with obj_id=0
                predictor.handle_request(dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=frame_idx,
                    points=points,
                    point_labels=point_labels,
                    obj_id=0,
                ))

                print(f"  [Info] Propagating '{label}'...")
                global_oid = _propagate(
                    predictor, session_id, H, W,
                    mask_dict, global_oid,
                    name_fn=lambda _oid, _lbl=label: _lbl,
                )

            print(f"\n[Info] Propagation complete – masks on {len(mask_dict)} frames")

            # ── 6. Save into scene.pkl ──
            scene_dict["mask"] = mask_dict
            with open(scene_path, "wb") as f:
                pickle.dump(scene_dict, f)
            print(f"[Info] Updated scene.pkl with masks: {scene_path}")

            # ── 7. Save annotated frames ──
            _save_annotated_frames(output_dir, mask_dict, images_dir)

        finally:
            predictor.handle_request(dict(type="close_session", session_id=session_id))

    finally:
        # ── 8. Clean up ──
        predictor.shutdown()
        print("[Info] SAM3 predictor shut down")



# ────────── entry point used by preprocess_manager ────────────────────
def main(
    config_file: str = "config/config.yaml",
    key_name: str = None,
    prompt_override: str = None,
    points_override=None,
):
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    keys = config["keys"]
    if key_name is not None:
        keys = [key_name]

    for key in keys:
        try:
            key_config = compose_configs(key, config)
            # Command-line overrides take precedence over config values
            if prompt_override is not None:
                key_config["segmentation_prompt"] = prompt_override
            if points_override is not None:
                key_config["segmentation_points"] = points_override
            run_sam3_segmentation(key, key_config)


        except Exception as e:
            print(f"[Error] Failed to process {key} in sam3_segmentation.py: {e}")
            import traceback
            traceback.print_exc()
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--key_name", type=str, default=None)
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        metavar="TEXT",
        help="Override segmentation_prompt (comma-separated, e.g. 'car,person')",
    )
    parser.add_argument(
        "--points",
        type=str,
        default=None,
        metavar="JSON",
        help=(
            "Override segmentation_points as a JSON string, e.g. "
            "'[{\"label\":\"obj\",\"points\":[[0.5,0.4]]}]'"
        ),
    )
    args = parser.parse_args()

    points = None
    if args.points is not None:
        import json
        points = json.loads(args.points)

    main(args.config, args.key_name, prompt_override=args.prompt, points_override=points)

