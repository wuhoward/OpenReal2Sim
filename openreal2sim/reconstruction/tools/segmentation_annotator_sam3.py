"""
segmentation_annotator_sam3.py  ─────────────────────────────────────
SAM-3  video annotator (mask-dict + persist + delete + single-preview)
------------------------------------------------------------------
Replaces segmentation_annotator.py by swapping all SAM-2 / Grounding-DINO
logic with SAM-3's unified text / point / box prompt API.

1. key → LOAD  (automatically read outputs/<key>/scene/scene.pkl)
2. DETECT (text prompt) / positive/negative click → CONFIRM write into mask_dict
3. SAVE mask_dict  /  DELETE Object (by oid)
4. PROPAGATE: use current frame as seed for SAM-3 video propagation, keep global oid
   - remove duplicates if same name & IoU>0.95  - save colored visualization into annotated_images
------------------------------------------------------------------
Outputs:
    - outputs/<key>/scene/scene.pkl  (update with "mask")
Note:
    - "mask" : a dict of N frames of {
        frame_idx: {
            oid: {
                "name": # object name,
                "bbox": # [x1,y1,x2,y2],
                "mask": # [H,W] boolean array,
            },
            ...
        }
    }
"""

from __future__ import annotations
import re, cv2, sys, torch, pickle, gradio as gr, numpy as np
from pathlib import Path
from typing import Dict, Any
import supervision as sv

# ────────── Model loading  (SAM 3) ──────────
ROOT  = Path.cwd()
THIRD = ROOT / "third_party" / "sam3"
sys.path.insert(0, str(THIRD))

from sam3.model_builder import build_sam3_predictor

DEV  = "cuda" if torch.cuda.is_available() else "cpu"

# Build predictor – supports both image and video via request API
predictor = build_sam3_predictor(version="sam3")

OUT_ROOT = ROOT / "outputs"; OUT_ROOT.mkdir(exist_ok=True)

IMGBOX_H = 500  # display height in pixels, same as gr.Image(height=500)

# ────────── utils ──────────
def natural(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', p.stem)]

def load_frames(folder: Path):
    pics = sorted(sum((list(folder.glob(f"*.{e}")) for e in ["jpg","jpeg","png"]), []), key=natural)
    frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in pics]
    return pics, np.stack(frames, 0) if pics else ([], np.empty((0,)))

def overlay(img, mask, color, a=.45):
    out = img.copy()
    out[mask] = out[mask]*(1-a)+np.array(color)*a
    return out.astype(np.uint8)

def to_original_xy(x_disp: int, y_disp: int, H: int, W: int) -> tuple[int, int]:
    """
    Map display coordinates (from Gradio Image.select) back to original pixel coordinates.
    Assumes the image is rendered at fixed display height IMGBOX_H with preserved aspect ratio.
    """
    if H <= 0 or W <= 0:
        return x_disp, y_disp
    scale = IMGBOX_H / float(H)  # browser uses same scale on both axes
    x = int(round(x_disp / scale))
    y = int(round(y_disp / scale))
    # clamp to bounds
    x = max(0, min(W - 1, x))
    y = max(0, min(H - 1, y))
    return x, y

def abs_to_rel_coords(coords, IMG_WIDTH, IMG_HEIGHT, coord_type="point"):
    """Convert absolute coordinates to relative coordinates (0-1 range)

    Args:
        coords: List of coordinates
        coord_type: 'point' for [x, y] or 'box' for [x, y, w, h]
    """
    if coord_type == "point":
        return [[x / IMG_WIDTH, y / IMG_HEIGHT] for x, y in coords]
    elif coord_type == "box":
        return [
            [x / IMG_WIDTH, y / IMG_HEIGHT, w / IMG_WIDTH, h / IMG_HEIGHT]
            for x, y, w, h in coords
        ]
    else:
        raise ValueError(f"Unknown coord_type: {coord_type}")

# ────────── supervision annotators (reuse) ──────────
MASK_ANN  = sv.MaskAnnotator()
BOX_ANN   = sv.BoxAnnotator()
LABEL_ANN = sv.LabelAnnotator()

def draw_objects(img: np.ndarray, objs: Dict[int, Dict]) -> np.ndarray:
    """Draw all masks/bboxes/text in objs onto img at once"""
    if not objs:
        return img

    masks = np.stack([o["mask"] for o in objs.values()])
    xyxy  = np.stack([o["bbox"] for o in objs.values()])
    class_ids = np.array(list(objs.keys()))
    det = sv.Detections(xyxy=xyxy, mask=masks, class_id=class_ids)

    img = MASK_ANN.annotate(img, det)
    img = BOX_ANN .annotate(img, det)
    labels = [f"{oid}_{objs[oid]['name']}" for oid in det.class_id]
    img = LABEL_ANN.annotate(img, det, labels=labels)
    return img

# ────────── mask_dict I/O ──────────
def save_mask_dict(out_dir: Path, mdict: Dict[int,Dict]):
    scene_path = out_dir / "scene/scene.pkl"
    with open(scene_path, "rb") as f:
        scene_dict = pickle.load(f)
    scene_dict["mask"] = mdict
    with open(out_dir / "scene/scene.pkl", "wb") as f:
        pickle.dump(scene_dict, f)
    
    vis_dir=OUT_ROOT/S["key"]/ "annotated_images"; vis_dir.mkdir(parents=True,exist_ok=True)
    T=len(S["frames"])
    for i in range(T):
        cv2.imwrite(str(vis_dir/f"{i:06d}.jpg"),cv2.cvtColor(render(i),cv2.COLOR_RGB2BGR))


def load_mask_dict(pkl: Path):
    with open(pkl,"rb") as f: return pickle.load(f)

# ────────── IoU & insertion utils ──────────
def mask_iou(a: np.ndarray, b: np.ndarray)->float:
    inter=np.logical_and(a,b).sum(); union=np.logical_or(a,b).sum()
    return 0. if union==0 else inter/union

def add_mask_unique(fid:int,name:str,bbox,mask,*,iou_thr=.95,oid:int|None=None):
    S["mask_dict"].setdefault(fid,{})
    for ex_oid,o in S["mask_dict"][fid].items():
        if o["name"]==name and mask_iou(o["mask"],mask)>iou_thr:
            o["bbox"],o["mask"]=bbox,mask; return
    if oid is None:
        oid=S["next_oid"]; S["next_oid"]+=1
    S["mask_dict"][fid][oid]={"name":name,"bbox":bbox,"mask":mask}

# ────────── SAM-3 wrappers  ──────────
_video_session_id: str | None = None  # track session for video predictor

def _ensure_video_session():
    """Start a SAM-3 video session on the resized-images directory, if not already active."""
    global _video_session_id
    if _video_session_id is not None:
        return _video_session_id
    resp = predictor.handle_request(dict(
        type="start_session",
        resource_path=str(S["resized_dir"]),
    ))
    _video_session_id = resp["session_id"]
    return _video_session_id

def _close_video_session():
    """Close the current SAM-3 session (if any)."""
    global _video_session_id
    if _video_session_id is None:
        return
    try:
        predictor.handle_request(dict(type="close_session", session_id=_video_session_id))
    except Exception:
        pass
    _video_session_id = None

def _reset_video_session():
    """Reset state within the current SAM-3 session."""
    global _video_session_id
    if _video_session_id is None:
        return
    predictor.handle_request(dict(type="reset_session", session_id=_video_session_id))

def detect_with_text(img: np.ndarray, txt: str):
    """
    Use SAM-3's text-based prompting on a single frame to detect objects.
    Returns (obj_ids, binary_masks, boxes_xywh, texts) from the prompt response.
    """
    sid = _ensure_video_session()
    _reset_video_session()  # clear any previous prompts

    with torch.autocast("cuda", dtype=torch.bfloat16):
        resp = predictor.handle_request(dict(
            type="add_prompt",
            session_id=sid,
            frame_index=S["cur"],
            text=txt,
        ))
    outputs = resp.get("outputs", {})
    obj_ids = outputs.get("out_obj_ids", np.array([], dtype=np.int64))
    masks = outputs.get("out_binary_masks", np.zeros((0,) + img.shape[:2], dtype=bool))
    boxes = outputs.get("out_boxes_xywh", np.zeros((0, 4), dtype=np.float32))
    texts = outputs.get("out_texts", [txt] * len(obj_ids))
    return obj_ids, masks, boxes, texts

def mask_from_points_sam3(img: np.ndarray, pts: list):
    """
    Use SAM-3's point-based prompting on the current frame.
    pts = [(x, y, label), ...] where label=1 for positive, 0 for negative.
    Returns masks array of shape (N, H, W) bool.
    """
    if not pts:
        return None
    sid = _ensure_video_session()
    _reset_video_session()

    H, W = img.shape[:2]
    points_abs = [[x, y] for x, y, _ in pts]
    points = abs_to_rel_coords(points_abs, W, H, coord_type="point")
    point_labels = [int(l) for *_, l in pts]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Dummy prompt to initialize the frame cache for point propagation
        predictor.handle_request(dict(
            type="add_prompt",
            session_id=sid,
            frame_index=S["cur"],
            text="visual",
        ))
        _ = predictor.handle_stream_request(dict(
            type="propagate_in_video",
            session_id=sid,
            propagation_direction="backward",
            start_frame_index=S["cur"],
        ))

        resp = predictor.handle_request(dict(
            type="add_prompt",
            session_id=sid,
            frame_index=S["cur"],
            points=points,
            point_labels=point_labels,
            obj_id=0,  # SAM3 requires obj_id with point prompts
        ))
    outputs = resp.get("outputs", {})
    masks = outputs.get("out_binary_masks", None)
    if masks is None or len(masks) == 0:
        return None
    return masks  # (N, H, W) bool


# ────────── Global state ──────────
S: Dict[str,Any]={"mask_dict":{}, "next_oid":1}

# ────────── Rendering ──────────
def render(idx:int):
    if "frames" not in S or idx>=len(S["frames"]): return np.zeros((60,60,3),np.uint8)
    img=draw_objects(S["frames"][idx].copy(),S["mask_dict"].get(idx,{}))
    if idx==S.get("cur",-1) and S.get("pending") is not None:
        img=overlay(img,S["pending"].any(0),(255,0,0))
    for x,y,l in S.get("click",[]): cv2.drawMarker(img,(x,y),(0,255,0) if l else (255,0,0),8,2)
    return img

def prepare_data(key:str):
    scene_path = ROOT / Path(f"outputs/{key}/scene/scene.pkl")
    if not scene_path.is_file():
        return None, False, f"⚠️ scene.pkl not found in outputs/{key}/scene/"
    with open(scene_path, "rb") as f:
        scene_data = pickle.load(f)
    images = scene_data["images"]
    for i in range(len(images)):
        cv2.imwrite(str(OUT_ROOT/key/"resized_images"/f"{i:06d}.jpg"), cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR))
    return scene_data, True, f"✅ Prepared {len(images)} resized images from scene.pkl"

# ────────── Callbacks ──────────
def cb_load_key(k:str):
    k=k.strip()
    _close_video_session()  # close any previous session

    resized=OUT_ROOT/k/"resized_images"
    resized.mkdir(parents=True,exist_ok=True)
    scene_dict, success, info = prepare_data(k)  # prepare resized images from scene.pkl if not exist    
    if not success: return gr.update(),gr.update(),info
    if not k or not resized.exists(): return gr.update(),gr.update(),"⚠️ key/resized_images does not exist"
    _, frames=load_frames(resized);  n=len(frames)
    if n==0: return gr.update(),gr.update(),"⚠️ No frame images"
    
    mdict=scene_dict["mask"] if "mask" in scene_dict else {}

    all_ids=[oid for frame in mdict.values() for oid in frame.keys()]
    next_oid = max(all_ids)+1 if all_ids else 1

    S.clear(); S.update(key=k,resized_dir=resized,frames=frames,
                        cur=0,click=[],pending=None,mask_dict=mdict,next_oid=next_oid)
    slider_state=gr.update(minimum=0,maximum=n-1,value=0,step=1,interactive=n>1)
    return render(0),slider_state,f"✅ Loaded {n} frames (mask:{bool(mdict)})"

def cb_slider(i:int):
    S["cur"]=int(i); S["pending"]=None; S.pop("click",None)
    return render(S["cur"])

def cb_click(evt: gr.SelectData, typ: str):
    if "frames" not in S:
        return gr.update()
    x, y = int(evt.index[0]), int(evt.index[1])  # display coords == original coords when no scaling
    S.setdefault("click", []).append((x, y, 1 if typ == "positive" else 0))
    H, W = S["frames"][S["cur"]].shape[:2]
    rel = abs_to_rel_coords([[cx, cy] for cx, cy, _ in S["click"]], W, H, coord_type="point")
    labels = [l for *_, l in S["click"]]
    print(f"[DEBUG] click list (rel 0-1): {[(r[0], r[1], l) for r, l in zip(rel, labels)]}")
    S["pending"] = mask_from_points_sam3(S["frames"][S["cur"]], S["click"])
    return render(S["cur"])

def cb_undo():
    if S.get("click"): S["click"].pop()
    S["pending"]=mask_from_points_sam3(S["frames"][S["cur"]],S["click"])
    return render(S["cur"])

def cb_detect(img,txt):
    """Run text-based detection using SAM-3 (replaces GroundingDINO + SAM-2 pipeline)."""
    txt=txt.strip()
    if not txt: return "⚠️ Empty prompt", render(S["cur"])
    obj_ids, masks, boxes_xywh, texts = detect_with_text(img, txt)
    if len(obj_ids)==0: return "⚠️ No objects detected",render(S["cur"])

    S["pending"] = masks  # (N, H, W) bool
    H, W = S["frames"][S["cur"]].shape[:2]
    pending_info = []
    for i in range(len(obj_ids)):
        # Convert normalised xywh → absolute xyxy
        bx, by, bw, bh = boxes_xywh[i]
        x1, y1 = bx * W, by * H
        x2, y2 = (bx + bw) * W, (by + bh) * H
        name = texts[i] if i < len(texts) and texts[i] else txt
        pending_info.append({"name": name, "bbox": np.array([x1, y1, x2, y2], dtype=np.float32)})
    S["pending_info"] = pending_info
    return f"🔵 Preview {len(obj_ids)} mask(s), Confirm→Save", render(S["cur"])

def cb_confirm(name:str):
    if S.get("pending") is None: return "⚠️ No pending mask",render(S["cur"])
    idx,masks=S["cur"],S["pending"]
    infos=S.pop("pending_info",None) or [{"name":name or "pc_obj","bbox":sv.mask_to_xyxy(masks[0:1])[0]}]
    for mi,info in enumerate(infos):
        m=masks[mi] if masks.ndim==3 else masks
        add_mask_unique(idx,info["name"],info["bbox"],m)
    S["pending"]=None; S.pop("click",None)
    return "✅ Confirmed", render(idx)

def cb_save_dict():
    if "key" not in S: return "⚠️ Not loaded", render(S.get("cur",0))
    save_mask_dict(OUT_ROOT/S["key"],S["mask_dict"])
    return "💾 mask_dict saved", render(S["cur"])

def cb_delete(oid_txt:str):
    if not oid_txt.strip().isdigit(): return "⚠️ oid must be an integer", render(S["cur"])
    oid=int(oid_txt.strip()); cnt=0
    for objs in S["mask_dict"].values():
        if oid in objs: objs.pop(oid); cnt+=1
    if cnt==0: return f"ℹ️ oid {oid} not found", render(S["cur"])
    save_mask_dict(OUT_ROOT/S["key"],S["mask_dict"])
    return f"🗑️ Deleted oid {oid} (appeared in {cnt} frames)", render(S["cur"])

def cb_prop():
    """Propagate confirmed masks from current frame to all frames using SAM-3 video."""
    cur_idx=S.get("cur",0); cur_objs=S["mask_dict"].get(cur_idx,{})
    if not cur_objs: return "⚠️ No confirmed objects in current frame", render(cur_idx)

    sid = _ensure_video_session()
    _reset_video_session()  # clear any previous prompts

    T = len(S["frames"])
    H, W = S["frames"][0].shape[:2]

    # Add each confirmed mask as a separate prompt with its oid
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Dummy prompt to initialize the frame cache for point propagation
        predictor.handle_request(dict(
            type="add_prompt",
            session_id=sid,
            frame_index=cur_idx,
            text="visual",
        ))

        for oid, obj in cur_objs.items():
            mask = obj["mask"]
            # Use the mask center as a positive point prompt with specific obj_id
            ys, xs = np.where(mask)
            if len(ys) == 0:
                continue
            cy, cx = int(ys.mean()), int(xs.mean())
            rel_points = abs_to_rel_coords([[cx, cy]], W, H, coord_type="point")
            predictor.handle_request(dict(
                type="add_prompt",
                session_id=sid,
                frame_index=cur_idx,
                points=rel_points,
                point_labels=[1],
                obj_id=oid,
            ))

    # Propagate in both directions
    allm: Dict[int, Dict] = {}

    # Backward propagation
    with torch.autocast("cuda", dtype=torch.bfloat16):
        stream_bg = predictor.handle_stream_request(dict(
            type="propagate_in_video",
            session_id=sid,
            propagation_direction="backward",
            start_frame_index=cur_idx,
        ))
        
        for out in stream_bg:
            fi = out["frame_index"]
        outputs = out["outputs"]
        obj_ids = outputs.get("out_obj_ids", np.array([], dtype=np.int64))
        binary_masks = outputs.get("out_binary_masks", np.zeros((0, H, W), dtype=bool))
        allm.setdefault(fi, {})
        for ii, oid_val in enumerate(obj_ids):
            allm[fi][int(oid_val)] = binary_masks[ii]

    for fi, objs in allm.items():
        for oid, m in objs.items():
            mask = np.squeeze(m)
            bbox = sv.mask_to_xyxy(mask[None])[0]
            name = cur_objs[oid]["name"]
            add_mask_unique(fi, name, bbox, mask, iou_thr=.99, oid=oid)

    # Forward propagation
    allm.clear()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        stream_fg = predictor.handle_stream_request(dict(
            type="propagate_in_video",
            session_id=sid,
            propagation_direction="forward",
            start_frame_index=cur_idx,
        ))
        
        for out in stream_fg:
            fi = out["frame_index"]
        outputs = out["outputs"]
        obj_ids = outputs.get("out_obj_ids", np.array([], dtype=np.int64))
        binary_masks = outputs.get("out_binary_masks", np.zeros((0, H, W), dtype=bool))
        allm.setdefault(fi, {})
        for ii, oid_val in enumerate(obj_ids):
            allm[fi][int(oid_val)] = binary_masks[ii]

    for fi, objs in allm.items():
        for oid, m in objs.items():
            mask = np.squeeze(m)
            bbox = sv.mask_to_xyxy(mask[None])[0]
            name = cur_objs[oid]["name"]
            add_mask_unique(fi, name, bbox, mask, iou_thr=.99, oid=oid)

    save_mask_dict(OUT_ROOT/S["key"], S["mask_dict"])
    return "✅ Propagation finished and saved", render(cur_idx)

def cb_reset(confirm_check):
    """Reset all annotations: clear mask_dict, reset object ID counter, and clean up state"""
    if "key" not in S: return "⚠️ Not loaded", render(S.get("cur",0)), gr.update(value=False)

    if not confirm_check:
        return "⚠️ Please check the confirmation box to reset", render(S.get("cur",0)), gr.update(value=False)

    # Clear all mask data
    S["mask_dict"] = {}
    S["next_oid"] = 1
    S["pending"] = None
    S.pop("click", None)
    S.pop("pending_info", None)

    # Reset SAM-3 session state
    _reset_video_session()

    # Save the empty mask_dict to persist the reset
    save_mask_dict(OUT_ROOT/S["key"], S["mask_dict"])

    return "🔄 All annotations reset", render(S.get("cur", 0)), gr.update(value=False)

# ────────── GUI ──────────
css_prevent_image_drag = """
#sam-image-box img {
    user-drag: none;
    -webkit-user-drag: none;
}
"""


with gr.Blocks(title="SAM-3 Annotator", css=css_prevent_image_drag) as demo:
    gr.Markdown("1️⃣ LOAD → 2️⃣ DETECT/click→CONFIRM → 3️⃣ SAVE / DELETE / PROPAGATE")

    key_in, load_btn = gr.Text(label="Output-key"), gr.Button("LOAD")

    with gr.Row():
        prompt_in = gr.Text(label="Prompt")
        click_mode = gr.Radio(["positive","negative"], value="positive", label="Click type")
        pc_name = gr.Text(label="Point-click name", value="pc_obj")

    with gr.Row():
        det_btn, undo_btn = gr.Button("Detect"), gr.Button("Undo click")
        confirm_btn, save_btn = gr.Button("Confirm mask"), gr.Button("Save mask_dict")

    with gr.Row():
        del_oid = gr.Text(label="Delete oid")
        del_btn = gr.Button("Delete Object")

    gr.Markdown("---")
    gr.Markdown("⚠️ **DANGER ZONE**: Reset will permanently delete all annotations and cannot be undone!")
    with gr.Row():
        reset_confirm_check = gr.Checkbox(label="I understand this will delete all masks and reset object IDs", value=False)
        reset_btn = gr.Button("⚠️ Reset All Annotations", variant="stop")

    slider = gr.Slider(0,1,1,label="Frame",interactive=False)
    imgbox = gr.Image(type="numpy",label="Preview", elem_id="sam-image-box")

    prop_btn, logbox = gr.Button("PROPAGATE & SAVE"), gr.Textbox(label="Log")

    # Event binding
    load_btn.click(cb_load_key, key_in, [imgbox,slider,logbox])
    slider.change(cb_slider, slider, imgbox)

    imgbox.select(cb_click,[click_mode],imgbox)
    undo_btn.click(cb_undo,None,imgbox)

    det_btn.click(cb_detect,[imgbox,prompt_in],[logbox,imgbox])
    confirm_btn.click(cb_confirm, pc_name,[logbox,imgbox])
    save_btn.click(cb_save_dict, None,[logbox,imgbox])
    del_btn.click(cb_delete, del_oid,[logbox,imgbox])
    prop_btn.click(cb_prop, None,[logbox,imgbox])

    # Reset button event
    reset_btn.click(cb_reset, reset_confirm_check, [logbox, imgbox, reset_confirm_check])


# ────────── CLI ──────────
if __name__=="__main__":
    import argparse, os
    ap=argparse.ArgumentParser()
    ap.add_argument("--key",type=str,default="")
    ap.add_argument("--share",type=bool,default=True)
    ap.add_argument("--port",type=int,default=7860)
    args=ap.parse_args()

    if args.key: key_in.value=args.key
    demo.launch(share=args.share,server_port=args.port,server_name="0.0.0.0")
