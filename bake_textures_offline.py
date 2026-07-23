import os
import sys
from pathlib import Path
import trimesh
import numpy as np
import argparse

base_dir = Path.cwd()
sys.path.append(str(base_dir))

def bake_vertex_colors_to_texture(
    mesh: trimesh.Trimesh,
    texture_size: int = 2048,
) -> trimesh.Trimesh:
    """
    Convert a vertex-colored trimesh to a UV-mapped, texture-baked trimesh so that
    MuJoCo (which does not support vertex colors) can display it correctly.

    Steps:
      1. UV-unwrap with xatlas.
      2. For each UV texel, find the nearest mesh vertex and copy its color.
      3. Inpaint empty texels.
      4. Wrap the result as a PBRMaterial and return a new Trimesh.
    """
    import cv2
    try:
        import xatlas
    except ImportError:
        print("[Warning] xatlas not installed – vertex colors will NOT be baked. "
              "Install with: pip install xatlas")
        return mesh

    vertices = mesh.vertices  # (V, 3)
    faces    = mesh.faces     # (F, 3)

    # Extract per-vertex RGB (0-255)
    vc = mesh.visual.vertex_colors  # (V, 4) uint8
    if vc is None:
        return mesh
    vc_rgb = vc[:, :3].astype(np.float32)  # (V, 3)

    # ---- 1. UV unwrap ----
    vmapping, indices, uvs = xatlas.parametrize(vertices, faces)
    # vmapping: (V_new,) → original vertex index
    # indices:  (F, 3)   new face indices into V_new vertices
    # uvs:      (V_new, 2) in [0, 1]
    vertices_new = vertices[vmapping]
    vc_new       = vc_rgb[vmapping]  # per-new-vertex color

    # ---- 2. Rasterize vertex colors into a texture ----
    T = texture_size
    texture   = np.zeros((T, T, 3), dtype=np.float32)
    weight    = np.zeros((T, T),    dtype=np.float32)

    # Convert UVs to pixel coords (origin at top-left; v is flipped)
    px = (uvs[:, 0] * (T - 1)).astype(np.int32).clip(0, T - 1)
    py = ((1.0 - uvs[:, 1]) * (T - 1)).astype(np.int32).clip(0, T - 1)

    np.add.at(texture, (py, px), vc_new)
    np.add.at(weight,  (py, px), 1.0)

    # Also rasterize triangle interiors via barycentric interpolation
    for tri in indices:
        u0, u1, u2 = uvs[tri[0]], uvs[tri[1]], uvs[tri[2]]
        c0, c1, c2 = vc_new[tri[0]], vc_new[tri[1]], vc_new[tri[2]]
        # bounding box in pixel space
        x0 = int(min(u0[0], u1[0], u2[0]) * T)
        x1 = int(max(u0[0], u1[0], u2[0]) * T) + 1
        y0 = int((1 - max(u0[1], u1[1], u2[1])) * T)
        y1 = int((1 - min(u0[1], u1[1], u2[1])) * T) + 1
        x0, x1 = max(x0, 0), min(x1, T)
        y0, y1 = max(y0, 0), min(y1, T)

        for yy in range(y0, y1):
            for xx in range(x0, x1):
                # pixel center in UV space
                pu = (xx + 0.5) / T
                pv = 1.0 - (yy + 0.5) / T
                # barycentric coords
                denom = ((u1[1]-u2[1])*(u0[0]-u2[0]) + (u2[0]-u1[0])*(u0[1]-u2[1]))
                if abs(denom) < 1e-10:
                    continue
                l0 = ((u1[1]-u2[1])*(pu-u2[0]) + (u2[0]-u1[0])*(pv-u2[1])) / denom
                l1 = ((u2[1]-u0[1])*(pu-u2[0]) + (u0[0]-u2[0])*(pv-u2[1])) / denom
                l2 = 1.0 - l0 - l1
                if l0 >= 0 and l1 >= 0 and l2 >= 0:
                    color = l0 * c0 + l1 * c1 + l2 * c2
                    texture[yy, xx] += color
                    weight[yy, xx]  += 1.0

    mask_filled = weight > 0
    texture[mask_filled] /= weight[mask_filled, None]

    # ---- 3. Inpaint empty texels ----
    inpaint_mask = (~mask_filled).astype(np.uint8)
    texture_u8   = texture.clip(0, 255).astype(np.uint8)
    texture_u8   = cv2.inpaint(texture_u8, inpaint_mask, 3, cv2.INPAINT_TELEA)

    # ---- 4. Build new trimesh with PBR material ----
    from PIL import Image
    tex_img  = Image.fromarray(texture_u8)
    material = trimesh.visual.material.PBRMaterial(
        roughnessFactor=1.0,
        baseColorTexture=tex_img,
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
    )
    new_mesh = trimesh.Trimesh(
        vertices=vertices_new,
        faces=indices,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
        process=False,
    )
    return new_mesh

def process_offline_meshes(keys, output_dir=base_dir / "outputs"):
    import json

    if not keys:
        print("No keys provided. Exiting.")
        return

    for key in keys:
        scene_dir = output_dir / key / "simulation"
        scene_json_path = scene_dir / "scene.json"

        if not scene_json_path.exists():
            print(f"[{key}] scene.json not found at {scene_json_path}. Skipping.")
            continue

        with open(scene_json_path, "r") as f:
            scene_config = json.load(f)

        # Collect all GLB paths from scene.json
        glb_paths = []

        # Object meshes (from "optimized" key)
        for obj_id, obj_cfg in scene_config.get("objects", {}).items():
            obj_path_str = obj_cfg.get("optimized", "")
            if not obj_path_str:
                continue
            # Handle /app/ prefix from Docker
            if obj_path_str.startswith("/app/"):
                obj_path_str = obj_path_str.replace("/app/", "")
            obj_path = Path(obj_path_str)
            if not obj_path.is_absolute():
                obj_path = scene_dir / obj_path.name
            glb_paths.append((f"{obj_id}_{obj_cfg.get('name', 'unknown')}", obj_path))

        print(f"[{key}] Found {len(glb_paths)} object mesh(es) in scene.json")

        for label, glb_path in glb_paths:
            if not glb_path.exists():
                print(f"  [{label}] File not found: {glb_path}. Skipping.")
                continue

            print(f"  [{label}] Checking {glb_path.name}...")
            try:
                mesh = trimesh.load(glb_path, force='mesh')

                has_vc = (
                    hasattr(mesh.visual, 'vertex_colors')
                    and mesh.visual.vertex_colors is not None
                    and not isinstance(mesh.visual, trimesh.visual.TextureVisuals)
                )

                if has_vc:
                    print(f"  [{label}] Found vertex colors. Baking to UV texture...")
                    baked = bake_vertex_colors_to_texture(mesh)
                    baked.export(str(glb_path))
                    print(f"  [{label}] Baked and saved to {glb_path.name}")
                elif isinstance(mesh.visual, trimesh.visual.TextureVisuals):
                    print(f"  [{label}] Already has UV texture. Skipping.")
                else:
                    print(f"  [{label}] No vertex colors or texture found. Skipping.")
            except Exception as e:
                print(f"  [{label}] Failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline bake vertex colors to UV textures for given scene keys.")
    parser.add_argument("keys", nargs="+", help="One or more scene keys to process.")
    args = parser.parse_args()
    
    process_offline_meshes(args.keys)
