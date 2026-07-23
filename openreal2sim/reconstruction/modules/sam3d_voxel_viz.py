#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate textured meshes for each segmented object in the scene.

Use MV-SAM3D instead of Hunyuan3D. Pass existing point clouds/pointmap instead
of recomputing DA3.
"""

import json, os, pickle, random, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import yaml

base_dir = Path.cwd()
output_dir = base_dir / "outputs"
# Add MV-SAM3D repo dir
MV_SAM3D_DIR = "/home/haoningwu_google_com/MV-SAM3D"
if MV_SAM3D_DIR not in sys.path:
  sys.path.insert(0, MV_SAM3D_DIR)

# Import inference
notebook_dir = os.path.join(MV_SAM3D_DIR, "notebook")
if notebook_dir not in sys.path:
  sys.path.insert(0, notebook_dir)
from inference import Inference


def depth_to_pointmap(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
  """Convert depth map to 3D pointmap in standard camera coordinate system

  (X: right, Y: down, Z: forward/depth)
  depth: (H, W) float array
  intrinsics: (3, 3) matrix
  returns: (3, H, W) pointmap
  """
  H, W = depth.shape
  v, u = np.indices((H, W))

  fx, fy = intrinsics[0, 0], intrinsics[1, 1]
  cx, cy = intrinsics[0, 2], intrinsics[1, 2]

  Z = depth
  X = (u - cx) * Z / fx
  Y = (v - cy) * Z / fy

  return np.stack([X, Y, Z], axis=0).astype(np.float32)


def save_object_png(
    orig_img: Image.Image,
    mask: np.ndarray,
    out_png: Path,
    bbox=None,
    margin: int = 5,
):
  h, w = mask.shape
  if bbox is None:
    ys, xs = np.where(mask)
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
  else:
    x1, y1, x2, y2 = map(int, bbox)

  x1 -= margin
  y1 -= margin
  x2 += margin
  y2 += margin
  x1, y1 = max(x1, 0), max(y1, 0)
  x2, y2 = min(x2, w - 1), min(y2, h - 1)

  crop_rgb = orig_img.crop((x1, y1, x2 + 1, y2 + 1)).convert("RGBA")
  crop_mask = mask[y1 : y2 + 1, x1 : x2 + 1]

  alpha = np.zeros((*crop_mask.shape, 1), np.uint8)
  alpha[crop_mask] = 255
  crop_rgb.putalpha(Image.fromarray(alpha.squeeze(), mode="L"))

  short_side = min(crop_rgb.width, crop_rgb.height)
  if short_side < 128:
    scale = 128 / short_side
    new_w = int(round(crop_rgb.width * scale))
    new_h = int(round(crop_rgb.height * scale))
    crop_rgb = crop_rgb.resize((new_w, new_h), Image.LANCZOS)

  crop_rgb.save(out_png)


def load_obj_masks_all_frames(data: dict):
  objs = {}
  for frame_idx in sorted(data.keys()):
    frame_objs = data[frame_idx]
    for oid, item in frame_objs.items():
      lbl = item["name"]
      if lbl in ("hand", "robot"):
        continue
      if oid not in objs:
        objs[oid] = {
            "oid": oid,
            "name": lbl,
            "frames": [],
        }
      objs[oid]["frames"].append({
          "frame_idx": frame_idx,
          "mask": item["mask"].astype(bool),
          "bbox": item["bbox"],
      })
  return objs


def _get_sam3d_cfg(key: str, raw_cfg: dict) -> dict:
  """Merge global and local reconstruction.sam3d settings for a given key."""
  global_sam3d = (
      raw_cfg.get("global", {}).get("reconstruction", {}).get("sam3d", {})
  )
  local_sam3d = (
      raw_cfg.get("local", {})
      .get(key, {})
      .get("reconstruction", {})
      .get("sam3d", {})
  )
  merged = {**global_sam3d, **local_sam3d}
  return merged


def object_mesh_generation_sam3d(keys, key_scene_dicts, key_cfgs, raw_cfg=None):
  config_path = (
      "/home/haoningwu_google_com/sam-3d-objects/checkpoints/hf/pipeline.yaml"
  )
  print(f"[Info] Loading MV-SAM3D with config: {config_path}")
  inference = Inference(config_path, compile=False)

  for key in keys:
    print(f"[Info] Processing {key}...\n")
    scene_dict = key_scene_dicts[key]
    sam3d_cfg = _get_sam3d_cfg(key, raw_cfg) if raw_cfg else {}
    visualize_per_view_voxels = sam3d_cfg.get("visualize_per_view_voxels", True)
    if visualize_per_view_voxels:
      print(f"[Info] [{key}] Per-view voxel visualization is ENABLED.")
    objs = load_obj_masks_all_frames(scene_dict["mask"])

    out_dir = output_dir / (key + "_sam3d") / "reconstruction" / "objects"
    out_dir.mkdir(parents=True, exist_ok=True)

    images = scene_dict["images"]  # [N, H, W, 3]
    depths = scene_dict.get("depths", None)  # [N, H, W] or None
    intrinsics = scene_dict["intrinsics"]  # [3, 3]
    extrinsics = scene_dict["extrinsics"]  # [N, 3, 4] or [N, 4, 4]

    object_meta = {}

    for idx, (oid, item) in enumerate(objs.items()):
      name = item["name"]
      stem = f"{oid}_{name}"

      view_images = []
      view_masks = []
      view_pointmaps = []
      view_extrinsics = []

      first_mask = None
      indice_to_use = [0, 8, 16, 24, 32, 40, 48, 56]
      valid_indices = [x for x in indice_to_use if x < len(item["frames"])]

      for finfo in [item["frames"][x] for x in valid_indices]:
        fidx = finfo["frame_idx"]
        if (
            finfo["bbox"][2] == finfo["bbox"][0]
            or finfo["bbox"][3] == finfo["bbox"][1]
        ):
          continue

        # save crop just for downstream usage as in original
        frame_img_pil = Image.fromarray(images[fidx], mode="RGB")
        frame_png = out_dir / f"{stem}_f{fidx}.png"
        save_object_png(
            frame_img_pil, finfo["mask"], frame_png, bbox=finfo["bbox"]
        )

        # MV-SAM3D inputs (full images)
        view_images.append(images[fidx])
        view_masks.append((finfo["mask"].astype(np.uint8) * 255))

        # Get pointmap (prefer precomputed, else compute from depth)
        if "pointmaps" in scene_dict and scene_dict["pointmaps"] is not None:
          pm = scene_dict["pointmaps"][fidx].copy()  # (3, H, W)
        elif depths is not None:
          pm = depth_to_pointmap(depths[fidx], intrinsics)  # (3, H, W)
        else:
          pm = None

        if pm is not None:
          view_pointmaps.append(pm)
        view_extrinsics.append(extrinsics[fidx])

        if first_mask is None:
          first_mask = finfo["mask"]

      if len(view_images) == 0:
        print(f"[Warning] [{key}] No valid views for {stem}, skipping")
        continue

      print(
          f"[Info] [{key}] Running MV-SAM3D on {len(view_images)} views for"
          f" {stem}"
      )

      # Save pointmap visualizations as images
      if len(view_pointmaps) > 0:
        pm_vis_dir = out_dir / f"{stem}_pointmaps"
        pm_vis_dir.mkdir(parents=True, exist_ok=True)
        for vi, pm in enumerate(view_pointmaps):
          # pm shape: (3, H, W) — channels are X, Y, Z
          pm_hwc = np.transpose(pm, (1, 2, 0))  # (H, W, 3)

          # XYZ → RGB (normalize each channel to [0, 255])
          pm_norm = pm_hwc.copy()
          for ch in range(3):
            cmin, cmax = pm_norm[:, :, ch].min(), pm_norm[:, :, ch].max()
            if cmax - cmin > 1e-8:
              pm_norm[:, :, ch] = (pm_norm[:, :, ch] - cmin) / (cmax - cmin)
            else:
              pm_norm[:, :, ch] = 0.0
          pm_rgb = (pm_norm * 255).astype(np.uint8)
          Image.fromarray(pm_rgb).save(pm_vis_dir / f"view{vi:02d}_xyz.png")

          # Depth (Z channel) as viridis colormap
          z = pm_hwc[:, :, 2]
          z_min, z_max = z.min(), z.max()
          z_norm = (z - z_min) / (z_max - z_min + 1e-8)
          import matplotlib.cm as cm

          z_color = (cm.viridis(z_norm)[:, :, :3] * 255).astype(np.uint8)
          Image.fromarray(z_color).save(pm_vis_dir / f"view{vi:02d}_depth.png")

        print(
            f"[Info] [{key}] Saved {len(view_pointmaps)} pointmap images to"
            f" {pm_vis_dir}"
        )

      # Run inference
      result = inference._pipeline.run_multi_view(
          view_images=view_images,
          view_masks=view_masks,
          view_pointmaps=view_pointmaps if len(view_pointmaps) > 0 else None,
          seed=42,
          mode="multidiffusion",
          stage1_inference_steps=50,
          stage2_inference_steps=25,
          decode_formats=["mesh", "gaussian"],
          with_mesh_postprocess=False,
          with_texture_baking=False,
          use_vertex_color=True,
          attention_logger=None,
      )

      # ---- Per-view Voxel Geometry Visualization ----
      if visualize_per_view_voxels:
        print(f"[Info] [{key}] Running per-view Stage 1 for {stem}...")
        voxel_dir = out_dir / f"{stem}_voxels"
        voxel_dir.mkdir(parents=True, exist_ok=True)

        # Import entropy computation utilities
        from sam3d_objects.utils.cross_attention_logger import CrossAttentionLogger
        from sam3d_objects.utils.latent_weighting import compute_patch_entropy

        # Run Stage 1 independently for each view to get per-view voxels
        # and capture cross-attention for entropy computation
        per_view_coords = {}
        per_view_latents = {}
        per_view_entropy = {}  # per-voxel entropy from attention
        for vi in range(len(view_images)):
          print(
              f"[Info] [{key}] Stage 1 (single-view) for view"
              f" {vi}/{len(view_images)-1}"
          )
          sv_pointmap = None
          if len(view_pointmaps) > 0 and view_pointmaps[vi] is not None:
            sv_pointmap = torch.from_numpy(view_pointmaps[vi]).float()

          # Create a CrossAttentionLogger for this view to capture attention
          attn_save_dir = voxel_dir / f"attn_view{vi}"
          attn_logger = CrossAttentionLogger(
              save_dir=attn_save_dir,
              enabled_stages={"ss"},
              layer_indices=[6],  # Layer 6 is best per MV-SAM3D analysis
              reduce_heads=True,
              save_coords=True,
          )
          attn_logger.attach_to_pipeline(inference._pipeline)

          sv_result = inference._pipeline.run(
              image=view_images[vi],
              mask=view_masks[vi],
              seed=42,
              stage1_only=True,
              pointmap=sv_pointmap,
              attention_logger=attn_logger,
          )

          # Extract entropy from captured attention
          try:
            import glob
            attn_files = sorted(glob.glob(
                str(attn_save_dir / "ss" / "layer_06" / "step000_view00_*.pt")
            ))
            if attn_files:
              attn_data = torch.load(attn_files[0], map_location="cpu")
              attn_weights = attn_data["attention"]  # [B, L_latent, L_cond]
              entropy = compute_patch_entropy(
                  attn_weights, "image_cropped", normalize=True
              )  # [L_latent]
              per_view_entropy[vi] = entropy.numpy()
              print(
                  f"[Info] [{key}] View {vi}: entropy"
                  f" min={entropy.min():.4f}, max={entropy.max():.4f},"
                  f" mean={entropy.mean():.4f}"
              )
            else:
              print(f"[Warning] [{key}] View {vi}: no attention files found")
          except Exception as e:
            print(f"[Warning] [{key}] View {vi}: entropy extraction failed: {e}")
          finally:
            attn_logger.close()

          if "coords" in sv_result:
            per_view_coords[vi] = sv_result["coords"]
            print(
                f"[Info] [{key}] View {vi}:"
                f" {sv_result['coords'].shape[0]} voxels"
            )
          if "shape" in sv_result:
            per_view_latents[vi] = sv_result["shape"]

        # Also get fused coords/latent from multi-view result
        fused_coords = result.get("coords", None)
        fused_latent = result.get("shape", None)

        try:
          import plotly.graph_objects as go
          from sklearn.decomposition import PCA
          from scipy.spatial import cKDTree

          MAX_VIZ_PTS = 5000  # cap per-view points for interactive HTML

          def _downsample(coords_tensor, max_pts):
            """Randomly downsample if needed, return indices."""
            n = coords_tensor.shape[0]
            if n <= max_pts:
              return np.arange(n)
            return np.random.default_rng(42).choice(n, max_pts, replace=False)

          def _make_scatter3d(coords_tensor, name, color_vals=None,
                              solid_color=None, max_pts=MAX_VIZ_PTS):
            """Create a Plotly Scatter3d trace, downsampled."""
            idx = _downsample(coords_tensor, max_pts)
            c_np = coords_tensor.cpu().numpy()[idx]
            x, y, z = c_np[:, 1], c_np[:, 2], c_np[:, 3]
            n_total = coords_tensor.shape[0]
            subtitle = f" ({n_total} pts"
            #if len(idx) < n_total:
            #  subtitle += f", showing {len(idx)}"
            subtitle += ")"
            marker = dict(size=1.5, opacity=0.7)
            if color_vals is not None:
              marker["color"] = color_vals[idx].tolist()
              marker["colorscale"] = "Viridis"
              marker["showscale"] = False
            elif solid_color is not None:
              marker["color"] = solid_color
            else:
              marker["color"] = "steelblue"
            return go.Scatter3d(
                x=x.tolist(), y=y.tolist(), z=z.tolist(),
                mode="markers", marker=marker,
                name=name + subtitle,
                hoverinfo="name",
            )

          def _fig_to_div(fig, div_id):
            """Convert plotly figure to an HTML div string."""
            return fig.to_html(
                full_html=False, include_plotlyjs=False, div_id=div_id
            )

          def _chamfer_distance(coords_a, coords_b):
            """Compute symmetric Chamfer distance between two voxel sets."""
            a = coords_a.cpu().numpy()[:, 1:].astype(float)
            b = coords_b.cpu().numpy()[:, 1:].astype(float)
            tree_a = cKDTree(a)
            tree_b = cKDTree(b)
            d_a2b = tree_b.query(a)[0].mean()
            d_b2a = tree_a.query(b)[0].mean()
            return (d_a2b + d_b2a) / 2.0

          def _principal_axes_traces(coords_tensor, label="",
                                     axis_colors=None, scale=1.0):
            """Compute spatial PCA and return 3 line traces for axes.

            Returns:
              traces: list of 3 Scatter3d line traces (PC1/PC2/PC3)
              centroid: (3,) array
              components: (3, 3) array – rows are eigenvectors
              explained_var: (3,) array – eigenvalues
            """
            if axis_colors is None:
              axis_colors = ["red", "green", "blue"]
            c_np = coords_tensor.cpu().numpy()[:, 1:].astype(float)  # (N, 3)
            centroid = c_np.mean(axis=0)
            spatial_pca = PCA(n_components=3)
            spatial_pca.fit(c_np)
            components = spatial_pca.components_       # (3, 3)
            explained_var = spatial_pca.explained_variance_  # (3,)
            # Scale axes by sqrt(eigenvalue) for visual proportionality
            lengths = np.sqrt(explained_var) * scale
            traces = []
            axis_labels = ["PC1", "PC2", "PC3"]
            for ai in range(3):
              direction = components[ai] * lengths[ai]
              end = centroid + direction
              traces.append(go.Scatter3d(
                  x=[centroid[0], end[0]],
                  y=[centroid[1], end[1]],
                  z=[centroid[2], end[2]],
                  mode="lines+markers",
                  line=dict(color=axis_colors[ai], width=6),
                  marker=dict(
                      size=[3, 5], color=axis_colors[ai],
                      symbol=["circle", "diamond"],
                  ),
                  name=f"{label} {axis_labels[ai]}"
                       f" ({explained_var[ai]:.1f})",
                  hoverinfo="name",
                  showlegend=True,
              ))
            return traces, centroid, components, explained_var

          # ---- Map entropy weights to voxel coords ----
          # Entropy is computed on the downsampled latent space.
          # We need to map it back to the full voxel coords.
          per_view_entropy_mapped = {}  # vi -> np.array of shape [N_voxels]

          for vi, coords_t in sorted(per_view_coords.items()):
            n_voxels = coords_t.shape[0]
            if vi in per_view_entropy:
              entropy_vals = per_view_entropy[vi]  # [L_latent]
              L_latent = len(entropy_vals)
              if L_latent == n_voxels:
                # Exact match — no downsampling
                per_view_entropy_mapped[vi] = entropy_vals
              elif L_latent < n_voxels:
                # Entropy was computed on downsampled coords.
                # Map each voxel to its nearest downsampled latent index
                # by dividing coords by the downsample factor (typically 4)
                c_np = coords_t.cpu().numpy()
                idx_z = np.clip(c_np[:, 1] // 4, 0, 15).astype(int)
                idx_y = np.clip(c_np[:, 2] // 4, 0, 15).astype(int)
                idx_x = np.clip(c_np[:, 3] // 4, 0, 15).astype(int)
                flat_idx = idx_z * 16 * 16 + idx_y * 16 + idx_x
                flat_idx = np.clip(flat_idx, 0, L_latent - 1)
                per_view_entropy_mapped[vi] = entropy_vals[flat_idx]
              else:
                # More entropy values than voxels — truncate
                per_view_entropy_mapped[vi] = entropy_vals[:n_voxels]
              print(
                  f"[Info] [{key}] View {vi}: mapped entropy to"
                  f" {n_voxels} voxels (L_latent={L_latent})"
              )
            else:
              # No entropy available — fall back to uniform
              per_view_entropy_mapped[vi] = np.ones(n_voxels) * 0.5
              print(
                  f"[Warning] [{key}] View {vi}: no entropy,"
                  f" using uniform 0.5"
              )

          # Build HTML
          html_parts = []
          html_parts.append(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Voxel Entropy Visualization – {stem}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ font-family: Arial, sans-serif; margin: 20px; background: #f8f8f8; }}
  h1 {{ color: #333; }}
  h2 {{ color: #555; margin-top: 40px; }}
  .plot-container {{ background: white; border-radius: 8px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 10px 0; padding: 10px; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .grid-item {{ flex: 1; min-width: 400px; }}
  table {{ border-collapse: collapse; margin: 10px 0; }}
  td, th {{ border: 1px solid #ccc; padding: 8px; text-align: center; }}
  th {{ background: #eee; }}
</style></head><body>
<h1>Voxel Analysis: {stem}</h1>
<p>Color = attention entropy (lower = higher confidence, darker = more certain).</p>
""")

          # Per-view entropy scatter plots + principal axes
          html_parts.append(
              "<h2>Per-View Voxels (Attention Entropy Coloring"
              " + Principal Axes)</h2>"
          )
          html_parts.append('<div class="grid">')
          per_view_axes = {}  # store axes info for comparison plot
          for vi, coords_t in sorted(per_view_coords.items()):
            if vi not in per_view_entropy_mapped:
              continue
            entropy_vals = per_view_entropy_mapped[vi]
            scatter = _make_scatter3d(
                coords_t, f"View {vi}", color_vals=entropy_vals
            )
            # Add principal axes
            ax_traces, centroid, components, expl_var = (
                _principal_axes_traces(coords_t, label=f"V{vi}")
            )
            per_view_axes[vi] = (centroid, components, expl_var)
            fig = go.Figure(data=[scatter] + ax_traces)
            fig.update_layout(
                scene=dict(aspectmode="data"),
                width=500, height=450,
                margin=dict(l=0, r=0, t=30, b=0),
            )
            html_parts.append(
                f'<div class="grid-item plot-container">'
                f'{_fig_to_div(fig, f"entropy_view_{vi}")}</div>'
            )
          html_parts.append("</div>")

          # Entropy statistics table
          if per_view_entropy_mapped:
            html_parts.append("<h3>Entropy Statistics</h3>")
            html_parts.append(
                "<table><tr><th>View</th><th>Min</th><th>Max</th>"
                "<th>Mean</th><th>Std</th><th>Num Voxels</th></tr>"
            )
            for vi in sorted(per_view_entropy_mapped.keys()):
              ev = per_view_entropy_mapped[vi]
              html_parts.append(
                  f"<tr><td>V{vi}</td>"
                  f"<td>{ev.min():.4f}</td>"
                  f"<td>{ev.max():.4f}</td>"
                  f"<td>{ev.mean():.4f}</td>"
                  f"<td>{ev.std():.4f}</td>"
                  f"<td>{len(ev)}</td></tr>"
              )
            html_parts.append("</table>")

          # All views overlaid
          view_colors = [
              "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
              "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
              "#bcbd22", "#17becf",
          ]
          if len(per_view_coords) > 1:
            html_parts.append(
                "<h2>All Views Overlaid (per-view color)</h2>"
            )
            traces = []
            for ci, (vi, coords_t) in enumerate(
                sorted(per_view_coords.items())
            ):
              traces.append(_make_scatter3d(
                  coords_t, f"View {vi}",
                  solid_color=view_colors[ci % len(view_colors)],
              ))
            fig = go.Figure(data=traces)
            fig.update_layout(
                title="All views overlaid (canonical space)",
                scene=dict(aspectmode="data"),
                width=800, height=600,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            html_parts.append(
                f'<div class="plot-container">'
                f'{_fig_to_div(fig, "all_views")}</div>'
            )

          # Principal axes comparison across views
          if len(per_view_axes) > 1:
            html_parts.append(
                "<h2>Principal Axes Comparison</h2>"
                "<p>Red=PC1, Green=PC2, Blue=PC3. "
                "Length ∝ √(eigenvalue). Diamond = axis tip.</p>"
            )
            ax_traces = []
            for ci, (vi, (centroid, components, expl_var)) in enumerate(
                sorted(per_view_axes.items())
            ):
              # Use lighter/darker shades per view for axes
              vc = view_colors[ci % len(view_colors)]
              # Also add the point cloud faintly
              ax_traces.append(_make_scatter3d(
                  per_view_coords[vi], f"V{vi} pts",
                  solid_color=vc, max_pts=2000,
              ))
              ax_traces[-1].marker.opacity = 0.15
              ax_traces[-1].marker.size = 1.0
              # Add axes for this view
              view_ax_traces, _, _, _ = _principal_axes_traces(
                  per_view_coords[vi], label=f"V{vi}"
              )
              ax_traces.extend(view_ax_traces)
            fig = go.Figure(data=ax_traces)
            fig.update_layout(
                title="Principal axes per view (canonical space)",
                scene=dict(aspectmode="data"),
                width=800, height=600,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            html_parts.append(
                f'<div class="plot-container">'
                f'{_fig_to_div(fig, "axes_comparison")}</div>'
            )

            # Axes alignment table
            html_parts.append(
                "<h3>Principal Axes Details</h3>"
                "<table><tr><th>View</th><th>Centroid (z,y,x)</th>"
                "<th>PC1 dir</th><th>PC2 dir</th><th>PC3 dir</th>"
                "<th>Var (PC1/PC2/PC3)</th></tr>"
            )
            for vi, (centroid, components, expl_var) in sorted(
                per_view_axes.items()
            ):
              c_str = f"({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f})"
              dirs = []
              for ai in range(3):
                d = components[ai]
                dirs.append(
                    f"({d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f})"
                )
              var_str = (
                  f"{expl_var[0]:.1f} / {expl_var[1]:.1f}"
                  f" / {expl_var[2]:.1f}"
              )
              html_parts.append(
                  f"<tr><td>V{vi}</td><td>{c_str}</td>"
                  f"<td>{dirs[0]}</td><td>{dirs[1]}</td>"
                  f"<td>{dirs[2]}</td><td>{var_str}</td></tr>"
              )
            html_parts.append("</table>")

          # Pairwise Chamfer distance
          view_ids = sorted(per_view_coords.keys())
          if len(view_ids) > 1:
            html_parts.append("<h2>Pairwise Chamfer Distance</h2>")
            n = len(view_ids)
            cd_matrix = np.zeros((n, n))
            for i in range(n):
              for j in range(i + 1, n):
                cd = _chamfer_distance(
                    per_view_coords[view_ids[i]],
                    per_view_coords[view_ids[j]],
                )
                cd_matrix[i, j] = cd
                cd_matrix[j, i] = cd

            labels = [f"V{vi}" for vi in view_ids]
            annot = [[f"{cd_matrix[i,j]:.2f}" for j in range(n)]
                     for i in range(n)]
            fig = go.Figure(data=go.Heatmap(
                z=cd_matrix.tolist(),
                x=labels, y=labels,
                text=annot,
                texttemplate="%{text}",
                colorscale="Viridis",
                colorbar=dict(title="CD"),
            ))
            fig.update_layout(
                title="Pairwise Chamfer Distance (voxel grid units)",
                width=max(400, 80 * n + 100),
                height=max(400, 80 * n + 100),
                xaxis_title="View", yaxis_title="View",
                yaxis=dict(autorange="reversed"),
            )
            html_parts.append(
                f'<div class="plot-container">'
                f'{_fig_to_div(fig, "chamfer_heatmap")}</div>'
            )

            # HTML table
            html_parts.append("<h3>Chamfer Distance Table</h3><table><tr><th></th>")
            for vi in view_ids:
              html_parts.append(f"<th>V{vi}</th>")
            html_parts.append("</tr>")
            for i, vi in enumerate(view_ids):
              html_parts.append(f"<tr><th>V{vi}</th>")
              for j in range(n):
                val = cd_matrix[i, j]
                bg = ' style="background:#e8f5e9"' if val == 0 else ""
                html_parts.append(f"<td{bg}>{val:.2f}</td>")
              html_parts.append("</tr>")
            html_parts.append("</table>")

            # Chamfer to fused
            if fused_coords is not None:
              html_parts.append(
                  "<h3>Chamfer Distance to Fused</h3>"
                  "<table><tr><th>View</th><th>CD to Fused</th></tr>"
              )
              for vi in view_ids:
                cd = _chamfer_distance(per_view_coords[vi], fused_coords)
                html_parts.append(
                    f"<tr><td>V{vi}</td><td>{cd:.2f}</td></tr>"
                )
              html_parts.append("</table>")

          html_parts.append("</body></html>")

          html_path = voxel_dir / "voxel_analysis.html"
          html_path.write_text("\n".join(html_parts))
          print(
              f"[Info] [{key}] Saved interactive visualization to"
              f" {html_path}"
          )
        except ImportError as e:
          print(f"[Warning] [{key}] Could not generate plots: {e}")

      opt_params_path_str = None
      optimized_glb_path_str = None

      if "glb" in result and result["glb"] is not None:
        canonical_glb_path = str(out_dir / f"{stem}.glb")
        result["glb"].export(canonical_glb_path)
        print(f"[Info] [{key}] MV-SAM3D reconstruction saved for {stem}")

        # ---- Pose Optimization (Layout Injection) ----
        run_pose_opt = sam3d_cfg.get("run_pose_optimization", False)
        if run_pose_opt and all(
            k in result for k in ["scale", "rotation", "translation"]
        ):
          try:
            from sam3d_objects.pose_align.pose_optimization import PoseOptimizer

            print(f"[Info] [{key}] Running Pose Optimization for {stem}")

            # Build target point cloud from all frames
            target_points_list = []
            for finfo in item["frames"]:
              fidx_val = finfo["frame_idx"]
              v_mask = finfo["mask"]
              v_pm = depth_to_pointmap(
                  depths[fidx_val], intrinsics
              )  # (3, H, W)
              v_pm_hwc = np.transpose(v_pm, (1, 2, 0))  # (H, W, 3)
              valid_pts_cam = v_pm_hwc[v_mask]
              if len(valid_pts_cam) == 0:
                continue
              ext = extrinsics[fidx_val]
              if ext.shape == (3, 4):
                w2c = np.eye(4)
                w2c[:3, :4] = ext
              else:
                w2c = ext
              c2w = np.linalg.inv(w2c)
              pts_homo = np.hstack(
                  (valid_pts_cam, np.ones((len(valid_pts_cam), 1)))
              )
              pts_world = (c2w @ pts_homo.T).T[:, :3]
              target_points_list.append(pts_world)

            if len(target_points_list) > 0:
              target_points = np.vstack(target_points_list)
              if len(target_points) > 100000:
                indices = np.random.choice(
                    len(target_points), 100000, replace=False
                )
                target_points = target_points[indices]

              initial_pose = {
                  "scale": (
                      result["scale"].cpu().numpy()
                      if torch.is_tensor(result["scale"])
                      else result["scale"]
                  ),
                  "rotation": (
                      result["rotation"].cpu().numpy()
                      if torch.is_tensor(result["rotation"])
                      else result["rotation"]
                  ),
                  "translation": (
                      result["translation"].cpu().numpy()
                      if torch.is_tensor(result["translation"])
                      else result["translation"]
                  ),
              }

              optimizer = PoseOptimizer(
                  canonical_mesh_path=canonical_glb_path,
                  initial_pose=initial_pose,
                  target_points=target_points,
                  alignment_matrix=np.eye(4),
                  device="cuda",
                  optimize_scale=sam3d_cfg.get(
                      "pose_opt_optimize_scale", False
                  ),
              )
              opt_history = optimizer.optimize(
                  num_iterations=sam3d_cfg.get("pose_opt_iterations", 300),
                  lr=sam3d_cfg.get("pose_opt_lr", 0.01),
                  early_stopping=True,
                  patience=50,
              )
              final_pose = optimizer.get_optimized_pose()

              # Save optimized params
              pose_opt_dir = out_dir / "pose_optimization"
              pose_opt_dir.mkdir(parents=True, exist_ok=True)
              opt_params_path = pose_opt_dir / f"{stem}_optimized_params.npz"
              np.savez(
                  opt_params_path,
                  scale=final_pose["scale"],
                  rotation=final_pose["rotation"],
                  translation=final_pose["translation"],
              )
              opt_params_path_str = str(opt_params_path)

              # Copy canonical GLB as the pose-optimized GLB
              import shutil

              optimized_glb_path = out_dir / f"{stem}_pose_optimized.glb"
              shutil.copy2(canonical_glb_path, str(optimized_glb_path))
              optimized_glb_path_str = str(optimized_glb_path)
              print(f"[Info] [{key}] Pose Optimization complete for {stem}")
            else:
              print(
                  f"[Warning] [{key}] No valid target points for pose"
                  f" optimization of {stem}"
              )
          except Exception as e:
            print(f"[Error] [{key}] Pose optimization failed for {stem}: {e}")
            import traceback

            traceback.print_exc()
      else:
        print(f"[Error] [{key}] MV-SAM3D failed to return a mesh for {stem}")

      # update scene_dict & save mask
      mask_png = out_dir / f"{stem}_mask.jpg"
      Image.fromarray(first_mask.astype(np.uint8) * 255).save(mask_png)

      object_meta[oid] = {
          "oid": oid,
          "name": name,
          "glb": str(out_dir / f"{stem}.glb"),
          "mask": first_mask,
      }
      if opt_params_path_str:
        object_meta[oid]["optimized_params"] = opt_params_path_str
      if optimized_glb_path_str:
        object_meta[oid]["pose_optimized_glb"] = optimized_glb_path_str

    scene_dict["objects"] = object_meta
    key_scene_dicts[key] = scene_dict
    scene_dir = base_dir / f"outputs/{key}_sam3d/scene"
    scene_dir.mkdir(parents=True, exist_ok=True)
    with open(scene_dir / "scene.pkl", "wb") as f:
      pickle.dump(scene_dict, f)

    print(f"[Info] [{key}] scene_dict updated.")

  return key_scene_dicts


if __name__ == "__main__":
  base_dir = Path.cwd()
  sys.path.append(str(base_dir))

  cfg_path = base_dir / "config" / "config.yaml"
  with open(cfg_path, "r") as f:
    cfg = yaml.safe_load(f)
  keys = cfg["keys"]

  from openreal2sim.preprocess.utils.compose_config import compose_configs

  key_cfgs = {key: compose_configs(key, cfg) for key in keys}
  key_scene_dicts = {}
  for key in keys:
    scene_pkl = base_dir / f"outputs/{key}/scene/scene.pkl"
    with open(scene_pkl, "rb") as f:
      scene_dict = pickle.load(f)
    key_scene_dicts[key] = scene_dict

  object_mesh_generation_sam3d(keys, key_scene_dicts, key_cfgs, raw_cfg=cfg)
