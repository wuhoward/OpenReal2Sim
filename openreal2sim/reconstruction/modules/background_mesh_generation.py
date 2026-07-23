#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate a textured background mesh from background point data.

Supports four modes, selected via ``bg_mesh_method`` in the config
(falls back to shape-based auto-detection when the key is absent):
  • **grid**      – bg_pts is (H, W, 6).  Builds a height-map mesh with UV-mapped
                    texture and optional thickness extrusion.
  • **poisson**   – bg_pts is (M, 6).  Runs Poisson surface reconstruction with
                    vertex colours transferred from the point cloud.
  • **delaunay**  – bg_pts is (M, 6).  Projects the cloud onto its principal plane,
                    runs 2-D Delaunay triangulation, lifts triangles back to 3-D and
                    assigns vertex colours from the point cloud.
  • **tsdf**      – bg_pts is (M, 6).  Voxelises the cloud into a TSDF volume,
                    then runs Marching Cubes (via skimage) to extract the iso-surface
                    and assigns vertex colours by nearest-neighbour lookup.

Inputs:
    - outputs/{key_name}/scene/scene.pkl  (must contain "bg_pts" in "recon")
Outputs:
    - outputs/{key_name}/reconstruction/background_textured_mesh.glb
    - outputs/{key_name}/reconstruction/ground_normal.ply  (debug)
Note:
    - added keys in "recon": "normal"
    - added keys in "info": "background", "groundplane_in_cam"
"""

from pathlib import Path
import numpy as np
import open3d as o3d
import trimesh
import yaml
import pickle
from PIL import Image
from scipy.spatial import Delaunay, cKDTree
from skimage.measure import marching_cubes


# ═══════════════════════════════════════════════════════════════════
#  Shared utilities
# ═══════════════════════════════════════════════════════════════════

def get_boundary_edges(mesh: trimesh.Trimesh):
    edges = np.vstack([
        mesh.faces[:, [0, 1]],
        mesh.faces[:, [1, 2]],
        mesh.faces[:, [2, 0]]
    ])
    edges = np.sort(edges, axis=1)
    edges_unique, counts = np.unique(edges, axis=0, return_counts=True)
    return edges_unique[counts == 1]


def add_thickness_below_mesh_preserve_texture(
    mesh: trimesh.Trimesh,
    thickness: float = 0.02,
    direction: np.ndarray | None = None,
) -> trimesh.Trimesh:
    dir_vec = (
        np.array([0, 0, -1], np.float32)
        if direction is None
        else direction.astype(np.float32)
    )
    dir_vec /= np.linalg.norm(dir_vec) + 1e-8

    top_v = mesh.vertices
    bot_v = top_v + dir_vec * thickness
    top_f = mesh.faces
    bot_f = top_f[:, ::-1] + len(top_v)

    side_faces = []
    for v0, v1 in get_boundary_edges(mesh):
        v0b, v1b = v0 + len(top_v), v1 + len(top_v)
        side_faces += [[v0, v1, v1b], [v0, v1b, v0b]]
    faces = np.vstack([top_f, bot_f, np.asarray(side_faces, int)])
    verts = np.vstack([top_v, bot_v])

    if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        uv_top = mesh.visual.uv
        uv_all = np.zeros((len(verts), 2), uv_top.dtype)
        uv_all[: len(uv_top)] = uv_top
        new_vis = trimesh.visual.TextureVisuals(
            uv=uv_all, image=mesh.visual.material.image
        )
    else:
        new_vis = mesh.visual

    return trimesh.Trimesh(vertices=verts, faces=faces, visual=new_vis, process=False)


def visualize_plane_normal(
    plane_pts, normal, filename, num_arrow_pts=200, normal_length=0.5
):
    plane_pts = np.asarray(plane_pts)
    normal = np.asarray(normal, dtype=float)
    normal = normal / (np.linalg.norm(normal) + 1e-8)

    plane_colors = np.tile(np.array([[0.6, 0.6, 0.6]]), (plane_pts.shape[0], 1))
    origin = plane_pts.mean(axis=0)
    arrow_points = (
        np.linspace(0, normal_length, num_arrow_pts).reshape(-1, 1) * normal
    ) + origin
    arrow_colors = np.tile(np.array([[1.0, 0.0, 0.0]]), (num_arrow_pts, 1))

    all_pts = np.vstack([plane_pts, arrow_points])
    all_colors = np.vstack([plane_colors, arrow_colors])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)
    o3d.io.write_point_cloud(str(filename), pcd)


def visualize_mesh_thickness_with_pointmap(
    scene_dir: Path,
    mesh: trimesh.Trimesh,
    pmap_xyz: np.ndarray,
    out_name: str = "mesh_thickness_debug.ply",
    ds_stride: int = 4,
):
    xyz = pmap_xyz.reshape(-1, 3)
    if ds_stride > 1:
        H, W, _ = pmap_xyz.shape
        r = np.arange(0, H, ds_stride)
        c = np.arange(0, W, ds_stride)
        idx = (r[:, None] * W + c[None, :]).reshape(-1)
        idx = idx[idx < xyz.shape[0]]
        xyz_bg = xyz[idx]
    else:
        xyz_bg = xyz
    xyz_bg = xyz_bg[np.all(np.isfinite(xyz_bg), axis=1)]
    col_bg = np.tile(np.array([[1.0, 0, 0]]), (xyz_bg.shape[0], 1))

    verts = np.asarray(mesh.vertices)
    nv = verts.shape[0] // 2
    vtop = verts[:nv]
    vbot = verts[nv:]
    col_top = np.tile(np.array([[1.0, 0.0, 0.0]]), (vtop.shape[0], 1))
    col_bot = np.tile(np.array([[0.0, 0.0, 1.0]]), (vbot.shape[0], 1))

    all_pts = np.vstack([xyz_bg, vtop, vbot])
    all_cols = np.vstack([col_bg, col_top, col_bot])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    pcd.colors = o3d.utility.Vector3dVector(all_cols)

    out_dir = scene_dir / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / out_name
    o3d.io.write_point_cloud(str(out_file), pcd)
    print(f"✓ thickness debug cloud saved: {out_file}")


# ═══════════════════════════════════════════════════════════════════
#  Mode 1 — Grid mesh  (bg_pts is (H, W, 6))
# ═══════════════════════════════════════════════════════════════════

def _build_mesh_grid(
    pmap: np.ndarray,
    recon: dict,
    cfg: dict,
    direction: np.ndarray,
    recon_dir: Path,
) -> trimesh.Trimesh:
    """Build a UV-textured height-map mesh from a structured (H, W, 6) point map."""
    H, W = pmap.shape[:2]
    H, W = recon["background"].shape[:2]
    img = recon["background"]
    img = Image.fromarray(np.ascontiguousarray(img), mode="RGB")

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

    uu, vv = np.meshgrid(
        np.linspace(0, 1, W, dtype=np.float32),
        np.linspace(1, 0, H, dtype=np.float32),
    )
    uv = np.stack([uu, vv], -1).reshape(-1, 2)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)

    # Ensure mesh normals point upwards (towards objects)
    upward_dir = -direction
    current_normal = np.nanmean(mesh.face_normals, axis=0)
    if np.dot(current_normal, upward_dir) < 0:
        mesh.faces = mesh.faces[:, ::-1]

    #thickness = cfg.get("bg_mesh_thickness", 0.02)
    #mesh = add_thickness_below_mesh_preserve_texture(mesh, thickness, direction)
    mesh.faces = np.vstack((mesh.faces, np.fliplr(mesh.faces)))

    #visualize_mesh_thickness_with_pointmap(recon_dir, mesh, pmap[..., :3])
    print(f"[Info] Grid mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
    return mesh


# ═══════════════════════════════════════════════════════════════════
#  Mode 2 — Poisson reconstruction  (bg_pts is (M, 6))
# ═══════════════════════════════════════════════════════════════════

def _build_mesh_poisson(
    pmap: np.ndarray,
    cfg: dict,
    key: str,
) -> trimesh.Trimesh:
    """Build a vertex-coloured mesh via Poisson reconstruction from an
    unstructured (M, 6) point cloud."""
    xyz = pmap[:, :3]
    rgb = pmap[:, 3:6]
    '''pcd = o3d.io.read_point_cloud("/home/haoningwu_google_com/Downloads/office_d4rt.ply")
    pcd = pcd.voxel_down_sample(voxel_size=0.005)
    #pcd, _ = pcd.remove_radius_outlier(nb_points=4, radius=0.1)
    xyz = np.asarray(pcd.points)
    rgb = np.asarray(pcd.colors)'''

    # Build Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    valid = np.all(np.isfinite(xyz), axis=1)
    pcd.points = o3d.utility.Vector3dVector(xyz[valid])
    pcd.colors = o3d.utility.Vector3dVector(rgb[valid])

    # Estimate normals
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
    )
    pcd.orient_normals_towards_camera_location(
        camera_location=np.array([0.0, 0.0, 0.0])
    )

    # Poisson surface reconstruction
    poisson_depth = cfg.get("bg_poisson_depth", 8)
    poisson_depth = 12
    print(
        f"[Info] [{key}] Running Poisson reconstruction "
        f"(depth={poisson_depth}) on {len(pcd.points)} points ..."
    )
    mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth, linear_fit=True
    )

    # Remove low-density vertices and crop to cloud bounding box
    vertices_to_remove = densities < np.quantile(densities, 0.08)
    mesh_o3d.remove_vertices_by_mask(vertices_to_remove)
    mesh_o3d.remove_unreferenced_vertices()
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh_o3d = mesh_o3d.crop(bbox)

    # Transfer vertex colours from nearest points in the cloud
    mesh_pts = np.asarray(mesh_o3d.vertices)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    vertex_colors = np.zeros((len(mesh_pts), 3), dtype=np.float64)
    for idx in range(len(mesh_pts)):
        _, nn_idx, _ = pcd_tree.search_knn_vector_3d(mesh_pts[idx], 1)
        vertex_colors[idx] = np.asarray(pcd.colors)[nn_idx[0]]
    mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)

    # Convert to trimesh for export
    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    v_colors = np.asarray(mesh_o3d.vertex_colors)
    v_colors_uint8 = (np.clip(v_colors, 0, 1) * 255).astype(np.uint8)
    v_colors_rgba = np.concatenate(
        [v_colors_uint8, np.full((len(v_colors_uint8), 1), 255, dtype=np.uint8)],
        axis=1,
    )

    mesh = trimesh.Trimesh(
        vertices=verts, faces=faces, vertex_colors=v_colors_rgba, process=False
    )
    # Double-side so both faces are visible during rendering
    mesh.faces = np.vstack((mesh.faces, np.fliplr(mesh.faces)))

    print(f"[Info] [{key}] Poisson mesh: {len(verts)} verts, {len(faces)} faces")
    return mesh


# ═══════════════════════════════════════════════════════════════════
#  Mode 3 — Delaunay Triangulation  (bg_pts is (M, 6))
# ═══════════════════════════════════════════════════════════════════

def _build_mesh_delaunay(
    pmap: np.ndarray,
    cfg: dict,
    key: str,
) -> trimesh.Trimesh:
    """Build a vertex-coloured mesh via 2-D Delaunay triangulation.

    Algorithm
    ---------
    1. Filter invalid points and (optionally) voxel-downsample.
    2. Project the 3-D cloud onto its two principal components (PCA),
       giving a 2-D point set that best preserves spatial spread.
    3. Run ``scipy.spatial.Delaunay`` on the 2-D projection.
    4. Optionally remove triangles whose longest edge exceeds
       ``bg_delaunay_max_edge`` (metres).  This prunes "cap" triangles
       that bridge large holes in the cloud.
    5. Lift the surviving triangles back to 3-D and attach vertex
       colours from the original point cloud.
    6. Double the faces so both sides are visible during rendering.
    """
    xyz = pmap[:, :3]
    rgb = pmap[:, 3:6]

    # ── 1. Remove non-finite points ──
    valid = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[valid]
    rgb = rgb[valid]

    if len(xyz) == 0:
        raise ValueError(f"[Error] [{key}] No finite points available for Delaunay meshing.")

    # Optional voxel downsampling to keep Delaunay tractable on large clouds
    voxel_size = cfg.get("bg_delaunay_voxel_size", 0.0)  # 0 = disabled
    if voxel_size > 0:
        pcd_tmp = o3d.geometry.PointCloud()
        pcd_tmp.points = o3d.utility.Vector3dVector(xyz)
        pcd_tmp.colors = o3d.utility.Vector3dVector(
            np.clip(rgb, 0.0, 1.0) if rgb.max() <= 1.0 else rgb / 255.0
        )
        pcd_tmp = pcd_tmp.voxel_down_sample(voxel_size)
        xyz = np.asarray(pcd_tmp.points)
        rgb = np.asarray(pcd_tmp.colors)
        print(f"[Info] [{key}] Delaunay: downsampled to {len(xyz)} points "
              f"(voxel_size={voxel_size})")

    # ── 2. PCA projection to 2-D ──
    centroid = xyz.mean(axis=0)
    xyz_c = xyz - centroid
    _, _, Vt = np.linalg.svd(xyz_c, full_matrices=False)
    # Take the two largest principal directions
    axes = Vt[:2]          # (2, 3)
    pts2d = xyz_c @ axes.T  # (N, 2)

    print(f"[Info] [{key}] Delaunay: triangulating {len(xyz)} points in 2-D PCA space ...")

    # ── 3. 2-D Delaunay triangulation ──
    tri = Delaunay(pts2d)
    faces = tri.simplices  # (F, 3)

    # ── 4. Optional long-edge pruning ──
    max_edge = cfg.get("bg_delaunay_max_edge", 0.0)  # 0 = disabled
    if max_edge > 0:
        v0 = xyz[faces[:, 0]]
        v1 = xyz[faces[:, 1]]
        v2 = xyz[faces[:, 2]]
        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        max_edges = np.maximum(np.maximum(e01, e12), e20)
        keep = max_edges <= max_edge
        faces = faces[keep]
        n_pruned = (~keep).sum()
        print(f"[Info] [{key}] Delaunay: pruned {n_pruned} long-edge triangles "
              f"(max_edge={max_edge} m), {len(faces)} remaining")

    if len(faces) == 0:
        raise RuntimeError(
            f"[Error] [{key}] All Delaunay triangles were pruned. "
            "Try increasing bg_delaunay_max_edge."
        )

    # ── 5. Build trimesh with vertex colours ──
    # Normalise colours to [0, 1] if stored as uint8
    rgb_f = rgb / 255.0 if rgb.max() > 1.0 else rgb.astype(np.float64)
    rgb_uint8 = (np.clip(rgb_f, 0, 1) * 255).astype(np.uint8)
    rgba = np.concatenate(
        [rgb_uint8, np.full((len(rgb_uint8), 1), 255, dtype=np.uint8)], axis=1
    )

    mesh = trimesh.Trimesh(
        vertices=xyz, faces=faces, vertex_colors=rgba, process=False
    )

    # ── 6. Double faces for two-sided rendering ──
    mesh.faces = np.vstack((mesh.faces, np.fliplr(mesh.faces)))

    print(f"[Info] [{key}] Delaunay mesh: {len(xyz)} verts, {len(mesh.faces)} faces")
    return mesh


# ═══════════════════════════════════════════════════════════════════
#  Mode 4 — TSDF + Marching Cubes  (bg_pts is (M, 6))
# ═══════════════════════════════════════════════════════════════════

def _build_mesh_tsdf(
    pmap: np.ndarray,
    cfg: dict,
    key: str,
) -> trimesh.Trimesh:
    """Build a vertex-coloured mesh via TSDF volume + Marching Cubes.

    Algorithm
    ---------
    1. Filter invalid points and (optionally) voxel-downsample.
    2. Estimate per-point normals (Open3D) oriented toward the camera origin.
    3. Allocate a regular 3-D voxel grid that covers the point cloud bounding
       box (padded by ``truncation`` on every side).
    4. For each voxel centre, find the nearest point and compute the signed
       distance: positive outside, negative inside the surface.
       The sign is derived from ``dot(voxel - nearest_pt, nearest_normal)``.
       Values are clamped to ``[-truncation, +truncation]`` and normalised to
       ``[-1, 1]`` (classic TSDF convention).
    5. Run ``skimage.measure.marching_cubes`` at the iso-level 0 to extract
       the surface triangles.
    6. Colour each extracted vertex via nearest-neighbour lookup into the
       original point cloud.
    7. Double the faces so both sides are visible during rendering.

    Config keys
    -----------
    bg_tsdf_voxel_size  : float, default 0.02  – voxel size in metres.
    bg_tsdf_truncation  : float, default 0.06  – truncation band (metres);
                          typically 3 × voxel_size is a good starting point.
    bg_tsdf_ds_voxel    : float, default 0.0   – pre-downsample voxel size
                          (0 = disabled). Use to speed up normal estimation on
                          very large clouds before building the TSDF.
    """
    xyz = pmap[:, :3]
    rgb = pmap[:, 3:6]

    # ── 1. Remove non-finite points ──
    valid = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[valid]
    rgb = rgb[valid]

    if len(xyz) == 0:
        raise ValueError(f"[Error] [{key}] No finite points available for TSDF meshing.")

    # Optional pre-downsampling to keep normal estimation tractable
    ds_voxel = cfg.get("bg_tsdf_ds_voxel", 0.0)
    if ds_voxel > 0:
        pcd_tmp = o3d.geometry.PointCloud()
        pcd_tmp.points = o3d.utility.Vector3dVector(xyz)
        pcd_tmp.colors = o3d.utility.Vector3dVector(
            np.clip(rgb, 0.0, 1.0) if rgb.max() <= 1.0 else rgb / 255.0
        )
        pcd_tmp = pcd_tmp.voxel_down_sample(ds_voxel)
        xyz = np.asarray(pcd_tmp.points)
        rgb = np.asarray(pcd_tmp.colors)
        print(f"[Info] [{key}] TSDF: pre-downsampled to {len(xyz)} points "
              f"(voxel_size={ds_voxel})")

    # ── 2. Estimate normals ──
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(
        np.clip(rgb, 0.0, 1.0) if rgb.max() <= 1.0 else rgb / 255.0
    )
    voxel_size = cfg.get("bg_tsdf_voxel_size", 0.02)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 5, max_nn=30
        )
    )
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
    normals = np.asarray(pcd.normals)  # (N, 3)

    # ── 3. Build voxel grid covering the point cloud ──
    truncation = cfg.get("bg_tsdf_truncation", voxel_size * 3)
    pad = truncation  # extra padding so marching cubes has full border cells
    bb_min = xyz.min(axis=0) - pad
    bb_max = xyz.max(axis=0) + pad
    grid_dims = np.ceil((bb_max - bb_min) / voxel_size).astype(int) + 1  # (3,)

    print(
        f"[Info] [{key}] TSDF: voxel_size={voxel_size}, truncation={truncation:.4f}, "
        f"grid={grid_dims[0]}×{grid_dims[1]}×{grid_dims[2]} "
        f"({grid_dims.prod():,} voxels) ..."
    )

    # Voxel centre coordinates  (Gx, Gy, Gz, 3)
    gx = np.arange(grid_dims[0]) * voxel_size + bb_min[0]
    gy = np.arange(grid_dims[1]) * voxel_size + bb_min[1]
    gz = np.arange(grid_dims[2]) * voxel_size + bb_min[2]
    grid_x, grid_y, grid_z = np.meshgrid(gx, gy, gz, indexing="ij")
    voxel_centers = np.stack(
        [grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1
    )  # (V, 3)

    # ── 4. Compute TSDF values ──
    tree = cKDTree(xyz)
    dists, nn_idx = tree.query(voxel_centers, workers=-1)  # (V,)

    # Sign: positive if the voxel is on the "outside" of the surface
    nn_normals = normals[nn_idx]                            # (V, 3)
    diff = voxel_centers - xyz[nn_idx]                     # (V, 3)
    sign = np.sign((diff * nn_normals).sum(axis=1))        # (V,)
    sign[sign == 0] = 1.0

    tsdf = np.clip(sign * dists / truncation, -1.0, 1.0)   # (V,) in [-1, 1]
    tsdf_vol = tsdf.reshape(grid_dims)                      # (Gx, Gy, Gz)

    # ── 5. Marching Cubes at TSDF = 0 ──
    try:
        verts_mc, faces_mc, _, _ = marching_cubes(
            tsdf_vol, level=0.0, spacing=(voxel_size, voxel_size, voxel_size)
        )
    except ValueError as e:
        raise RuntimeError(
            f"[Error] [{key}] Marching Cubes failed (no zero-crossing found). "
            f"Try decreasing bg_tsdf_voxel_size or bg_tsdf_truncation. Details: {e}"
        ) from e

    # Shift vertices back to world coordinates
    verts_mc = verts_mc + bb_min

    # ── 6. Colour vertices via nearest-neighbour lookup ──
    rgb_f = rgb / 255.0 if rgb.max() > 1.0 else rgb.astype(np.float64)
    _, nn_v = tree.query(verts_mc, workers=-1)
    rgb_verts = rgb_f[nn_v]
    rgb_uint8 = (np.clip(rgb_verts, 0, 1) * 255).astype(np.uint8)
    rgba = np.concatenate(
        [rgb_uint8, np.full((len(rgb_uint8), 1), 255, dtype=np.uint8)], axis=1
    )

    mesh = trimesh.Trimesh(
        vertices=verts_mc, faces=faces_mc, vertex_colors=rgba, process=False
    )

    # ── 7. Double faces for two-sided rendering ──
    mesh.faces = np.vstack((mesh.faces, np.fliplr(mesh.faces)))

    print(f"[Info] [{key}] TSDF mesh: {len(verts_mc)} verts, {len(mesh.faces)} faces")
    return mesh


# ═══════════════════════════════════════════════════════════════════
#  Core entry point
# ═══════════════════════════════════════════════════════════════════

def background_mesh_generation(keys, key_scene_dicts, key_cfgs):
    base_dir = Path.cwd()
    for key in keys:
        try:
            print(f"[Info] Processing {key}...\n")
            scene_dict = key_scene_dicts[key]
            cfg = key_cfgs[key]
            recon_dir = base_dir / f"outputs/{key}/reconstruction"
            recon_dir.mkdir(parents=True, exist_ok=True)
            recon = scene_dict.get("recon", {})
            if "bg_pts" not in recon:
                print(
                    f"[Error] No 'bg_pts' in 'recon' of {key}/scene/scene.pkl, "
                    "please run background_point_inpainting.py first!"
                )
                continue

            pmap = recon["bg_pts"]       # (H,W,6) or (M,6)
            fg_depth = recon["fg_depth"]
            K = scene_dict["intrinsics"].astype(np.float32)
            H, W = fg_depth.shape
            fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
            ii, jj = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
            z = fg_depth.reshape(-1)
            x = (ii.reshape(-1) - cx) * z / fx
            y = (jj.reshape(-1) - cy) * z / fy
            ref_pts = np.stack([x, y, z], 1).reshape(H, W, 3)

            # ── Ground plane estimation (for gravity alignment downstream) ──
            ground_mask = recon["ground_mask"]
            obj_mask = recon["object_mask"]

            plane_pts_src = ref_pts[ground_mask].reshape(-1, 3)
            plane_pts_src = plane_pts_src[np.all(np.isfinite(plane_pts_src), axis=1)]
            pcd_plane = o3d.geometry.PointCloud()
            pcd_plane.points = o3d.utility.Vector3dVector(plane_pts_src)
            plane_model, _ = pcd_plane.segment_plane(
                distance_threshold=0.01, ransac_n=10, num_iterations=2000
            )
            a, b, c, d = plane_model
            normal = np.array([a, b, c], np.float64)
            normal /= np.linalg.norm(normal) + 1e-12

            # Flip normal so it points toward the camera (visible side of the ground)
            # The vector p0 points from the camera to the ground. 
            # For the surface to be visible, its normal must point *against* the viewing ray.
            p0 = plane_pts_src.mean(axis=0)
            if np.dot(p0, normal) > 0:
                print(f"[Info] Flipping normal direction for {key} because it points away from the camera")
                normal = -normal

            # Select 4 random points on the ground for real-world alignment
            v_idx, u_idx = np.where(ground_mask)
            alignment_points = []
            if len(v_idx) >= 4:
                rand_indices = np.random.choice(len(v_idx), 4, replace=False)
                for idx in rand_indices:
                    u, v = int(u_idx[idx]), int(v_idx[idx])
                    xyz = ref_pts[v, u].tolist()
                    alignment_points.append({
                        "pixel": [u, v],  # [x, y] in image
                        "point": xyz      # [x, y, z] in camera space
                    })

            # Add fixed extra point (640, 30)
            u_fixed, v_fixed = 640, 30
            if 0 <= v_fixed < ref_pts.shape[0] and 0 <= u_fixed < ref_pts.shape[1]:
                xyz_fixed = ref_pts[v_fixed, u_fixed].tolist()
                alignment_points.append({
                    "pixel": [u_fixed, v_fixed],
                    "point": xyz_fixed
                })

            save_plane_normal_path = recon_dir / "ground_normal.ply"
            visualize_plane_normal(plane_pts_src, normal, save_plane_normal_path,
                                num_arrow_pts=200, normal_length=0.5)

            # background mesh thicken direction is opposite to ground normal (downward)
            direction = -normal
            print(f"[Info] plane normal = {normal}, thicken dir = {direction}")


            # ── Dispatch meshing based on bg_mesh_method config (or shape fallback) ──
            method = cfg.get("bg_mesh_method", "").lower()  # "grid" | "poisson" | "delaunay" | ""

            if pmap.ndim == 3:
                # Structured grid always uses grid mode regardless of config
                if method and method != "grid":
                    print(f"[Warning] [{key}] bg_mesh_method='{method}' ignored for "
                          "structured (H,W,6) bg_pts — forcing **grid** meshing")
                print(f"[Info] [{key}] bg_pts is (H,W,6) → using **grid** meshing")
                mesh = _build_mesh_grid(
                    pmap, recon, cfg, direction, recon_dir,
                )
            elif pmap.ndim == 2:
                if method == "delaunay":
                    print(f"[Info] [{key}] bg_pts is (M,6) → using **delaunay** meshing")
                    mesh = _build_mesh_delaunay(pmap, cfg, key)
                elif method == "tsdf":
                    print(f"[Info] [{key}] bg_pts is (M,6) → using **tsdf** meshing")
                    mesh = _build_mesh_tsdf(pmap, cfg, key)
                elif method == "poisson" or method == "":
                    # Default for unstructured clouds
                    print(f"[Info] [{key}] bg_pts is (M,6) → using **poisson** meshing")
                    mesh = _build_mesh_poisson(pmap, cfg, key)
                else:
                    raise ValueError(
                        f"[Error] [{key}] Unknown bg_mesh_method='{method}'. "
                        "Choose 'grid', 'poisson', 'delaunay', or 'tsdf'."
                    )
            else:
                raise ValueError(
                    f"[Error] [{key}] bg_pts has unexpected ndim={pmap.ndim}, "
                    "expected 2 (unstructured) or 3 (grid)."
                )

            mesh_path = recon_dir / "background_textured_mesh.glb"
            mesh.export(mesh_path)
            print(
                f"[Info] [{key}] background mesh saved: {mesh_path}  "
                f"({len(mesh.vertices)} verts, {len(mesh.faces)} faces)"
            )

            # update scene_dict
            scene_dict["info"] = scene_dict.get("info", {})
            scene_dict["info"]["background"] = {"original": str(mesh_path)}
            scene_dict["info"]["groundplane_in_cam"] = {
                "point": p0.tolist(),
                "normal": normal.tolist(),
                "alignment_points": alignment_points,
            }
            scene_dict["recon"]["normal"] = normal.astype(np.float32)
            key_scene_dicts[key] = scene_dict
            with open(base_dir / f"outputs/{key}/scene/scene.pkl", "wb") as f:
                pickle.dump(scene_dict, f)

            print(f"[Info] [{key}] scene_dict updated.")

        except Exception as e:
            print(f"[Error] Failed to process {key} in background_mesh_generation.py: {e}")
            import traceback
            traceback.print_exc()
    return key_scene_dicts


# ──────────────────── batch main ─────────────────────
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
            scene_pkl = base_dir / f"outputs/{key}/scene/scene.pkl"
            with open(scene_pkl, "rb") as f:
                scene_dict = pickle.load(f)
            key_scene_dicts[key] = scene_dict

        except Exception as e:
            print(f"[Error] Failed to process {key} in background_mesh_generation.py: {e}")
            import traceback
            traceback.print_exc()
    background_mesh_generation(keys, key_scene_dicts, key_cfgs)
