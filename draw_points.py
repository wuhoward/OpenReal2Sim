import cv2
import pickle
import numpy as np
import sys
from sklearn.cluster import KMeans

base_dir = "/app/outputs/YCB_0011"
img_path = f"{base_dir}/annotated_images/000000.jpg"
pkl_path = f"{base_dir}/scene/scene.pkl"
out_path = f"/app/annotated_images_with_points.jpg"

try:
    with open(pkl_path, "rb") as f:
        scene = pickle.load(f)
except Exception as e:
    print("Could not load", pkl_path, e)
    sys.exit(1)

mask_dict = scene.get("mask", {})
frame_0 = mask_dict.get(0, {})

clamp_mask = None
for oid, obj in frame_0.items():
    if "clamp" in obj["name"].lower():
        clamp_mask = obj["mask"]
        break

if clamp_mask is None:
    print("Could not find clamp mask.")
    sys.exit(1)

ys, xs = np.where(clamp_mask)
pixels = np.column_stack((xs, ys))

kmeans = KMeans(n_clusters=2, random_state=0).fit(pixels)
centers = kmeans.cluster_centers_

img = cv2.imread(img_path)
if img is None:
    print("Could not load image", img_path)
    sys.exit(1)

colors = [(0, 0, 255), (255, 0, 255)] # Red and Magenta points
for i, center in enumerate(centers):
    cx, cy = int(center[0]), int(center[1])
    cv2.drawMarker(img, (cx, cy), colors[i], markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)
    cv2.circle(img, (cx, cy), 5, (0, 255, 255), -1)

cv2.imwrite(out_path, img)
print(f"Saved edited image to {out_path}")
