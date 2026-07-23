import numpy as np
import pickle
import os

scenes = [
  "fall_cardboard_05_glass_01",
  "fall_h_rubber_01_table_04",
  "fall_h_rubber_05_rug_03",
  "fall_h_rubber_10_rug_01",
  "fall_p_block_04_glass_01",
  "fall_p_block_09_foam_01",
  "fall_p_block_09_table_04",
  "fall_p_block_12_metal_01",
  "fall_p_doll_06_table_01",
  "fall_rubber_05_metal_01",
  "fall_rubber_05_rug_03",
  "fall_w_block_10_foam_01",
  "fall_w_pole_07_metal_02",
  "reconphys_pencilbox",
  "reconphys_tower",
  "h_rubber_10_foam_01",
  "fall_p_doll_metal_01"
]

base_dir = "/home/haoningwu_google_com/OpenReal2Sim/outputs"

for scene in scenes:
    pkl_path = os.path.join(base_dir, scene, "scene", "scene.pkl")
    if not os.path.exists(pkl_path):
        print(f"Warning: {pkl_path} not found. Trying other paths...")
        # try checking directly under scene name or reconstruction
        for sub in ['', 'reconstruction']:
            alt_path = os.path.join(base_dir, scene, sub, "scene.pkl")
            if os.path.exists(alt_path):
                pkl_path = alt_path
                break
        if not os.path.exists(pkl_path):
            print(f"Could not find scene.pkl for {scene}")
            continue
        
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    camera_data = {}
    if 'intrinsics' in data:
        camera_data['intrinsics'] = data['intrinsics']
    if 'extrinsics' in data:
        camera_data['extrinsics'] = data['extrinsics']
    
    if 'info' in data and 'camera' in data['info']:
        for k, v in data['info']['camera'].items():
            camera_data[k] = v
            
    out_path = os.path.join(base_dir, f"{scene}_camera.npz")
    np.savez(out_path, **camera_data)
    print(f"Saved camera info to {out_path}")
