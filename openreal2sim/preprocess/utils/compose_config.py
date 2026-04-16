
default_config = {
    "fps": 25,
    "quality": 1,
    "resize": 1,
    "depth_refinement": True,
    "gpu": "0",
    "depth_predictor": "mapanything",  # "moge", "megasam", or "mapanything"
    "fx": None,
    "fy": None,
    "cx": None,
    "cy": None,
    "depth_scale": None,
    "depth_min": None,
    "depth_max": None,
    #"segmentation_prompt": "an orange and black cordless power drill, a white plastic bottle with a label, a dark red mug sitting inside a dark red bowl",
    #"segmentation_points": [{"label": "clamp", "points": [[0.239, 0.708], [0.378, 0.633]]}],
    "segmentation_frame_idx": 0,
    "use_per_obj_recon": False,
    #"sam3_det_nms_thresh": 0.9,  # <-- ADD THIS. Allow overlapping objects unless they overlap by > 80%
    #"sam3_new_det_thresh": 0.0,  # Optional: new object trust threshold
    #"sam3_score_thresh": 0.2,    # Optional: basic detection confidence
}

def compose_configs(key_name: str, config: dict) -> dict:
    ret_key_config = {}
    local_config = config["local"].get(key_name, {})
    local_config = local_config.get("preprocess", {})
    global_config = config.get("global", {})
    global_config = global_config.get("preprocess", {})
    for param in default_config.keys():
        value = local_config.get(param, global_config.get(param, default_config[param]))
        ret_key_config[param] = value
    print(f"[Info] Config for {key_name}: {ret_key_config}")
    return ret_key_config