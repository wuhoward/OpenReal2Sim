import numpy as np
import trimesh

H, W = 3, 3
pmap = np.zeros((H, W, 6))
# Create a plane at Z=5
for i in range(H):
    for j in range(W):
        pmap[i, j, :3] = [j, i, 5.0]

verts = pmap[..., :3].reshape(-1, 3)
faces = []
for i in range(H - 1):
    base = i * W
    for j in range(W - 1):
        faces += [
            [base + j, base + j + 1, base + j + W],
            [base + j + 1, base + j + W + 1, base + j + W],
        ]
faces = np.asarray(faces, dtype=np.int32)
mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
print("Default face normal mean:", mesh.face_normals.mean(axis=0))
