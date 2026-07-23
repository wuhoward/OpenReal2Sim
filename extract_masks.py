import os
import pickle
import numpy as np
from PIL import Image
import glob

scenes = [
    "YCB_0011",
    "EvalCorlPnpClampsInYellowTrayProcgen"
]

base_dir = "/home/haoningwu_google_com/OpenReal2Sim/outputs"
out_dir = "/home/haoningwu_google_com/OpenReal2Sim/outputs/dataset"

os.makedirs(out_dir, exist_ok=True)

for i, scene in enumerate(scenes):
    print(f"Processing {scene}...")
    scene_id = f"scene_{i+1:03d}"
    scene_out_dir = os.path.join(out_dir, scene_id)
    mask_out_dir = os.path.join(scene_out_dir, "gt_masks")
    os.makedirs(mask_out_dir, exist_ok=True)
    
    if scene == "robotic_0413_6":
        frame_idx = 6
    else:
        frame_idx = 0
        
    pkl_path = os.path.join(base_dir, scene, "scene", "scene.pkl")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    # Save image
    img_array = data['images'][frame_idx]
    img = Image.fromarray(img_array)
    img.save(os.path.join(scene_out_dir, "image.png"))
    
    # Try to find masks
    masks_found = False
    
    # Case 1: scene.pkl has 'mask'
    if 'mask' in data and len(data['mask'].keys()) > 0:
        mask_dict = data['mask'][frame_idx]
        for obj_id, obj_data in mask_dict.items():
            name = obj_data.get('name', f"object_{obj_id}")
            if name.lower() == "ground":
                continue
            mask_array = obj_data['mask']
            mask_img_array = (mask_array > 0).astype(np.uint8) * 255
            safe_name = "".join([c if c.isalnum() else "_" for c in name])
            filepath = os.path.join(mask_out_dir, f"{safe_name}.png")
            if os.path.exists(filepath):
                filepath = os.path.join(mask_out_dir, f"{safe_name}_{obj_id}.png")
            Image.fromarray(mask_img_array).save(filepath)
        masks_found = True
        



    if not masks_found:
        print(f"Warning: No masks found for {scene}")

print("Extraction complete!")
