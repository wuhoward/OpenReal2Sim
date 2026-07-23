#!/usr/bin/env python3
"""
Generate an interactive 3D HTML visualization of camera poses and object point clouds.
All scenes rendered in a single HTML with a sidebar to switch between them.

Usage:
    python scripts/visualize_camera_poses.py --config config/config.yaml
"""

import pickle, json, argparse
import numpy as np
from pathlib import Path
import yaml

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Camera Poses — All Scenes</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ background: #0a0a0f; color: #e0e0e0; font-family: 'Inter', system-ui, sans-serif; overflow: hidden; display: flex; }}

  #sidebar {{
    width: 260px; min-width: 260px; height: 100vh;
    background: rgba(12,12,20,0.95); border-right: 1px solid rgba(255,255,255,0.06);
    display: flex; flex-direction: column; z-index: 20; overflow-y: auto;
  }}
  #sidebar h1 {{
    font-size: 14px; font-weight: 700; padding: 18px 16px 10px;
    color: #7eb8ff; letter-spacing: 0.5px; text-transform: uppercase;
  }}
  #sidebar .scene-btn {{
    display: block; width: calc(100% - 16px); margin: 2px 8px; padding: 10px 12px;
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    color: #b0b0c0; font-size: 12px; font-family: 'SF Mono', 'Fira Code', monospace;
    cursor: pointer; text-align: left; transition: all 0.15s;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  #sidebar .scene-btn:hover {{ background: rgba(126,184,255,0.08); color: #fff; }}
  #sidebar .scene-btn.active {{
    background: rgba(126,184,255,0.15); border-color: rgba(126,184,255,0.3);
    color: #7eb8ff; font-weight: 600;
  }}
  #sidebar .scene-btn .meta {{ font-size: 10px; opacity: 0.5; margin-left: 4px; }}

  #sidebar .controls {{
    padding: 12px 16px; border-top: 1px solid rgba(255,255,255,0.06); margin-top: auto;
  }}
  #sidebar .controls label {{
    font-size: 11px; display: flex; align-items: center; gap: 6px; margin: 4px 0; cursor: pointer;
  }}
  #sidebar .controls input[type=range] {{ flex:1; accent-color: #7eb8ff; }}

  #canvas-wrap {{ flex: 1; position: relative; }}
  #info {{
    position: absolute; top: 16px; left: 16px; z-index: 10;
    background: rgba(15,15,25,0.85); backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 12px;
    padding: 14px 18px; max-width: 340px;
  }}
  #info h2 {{ font-size: 14px; font-weight: 600; margin-bottom: 4px; color: #7eb8ff; }}
  #info p {{ font-size: 11px; line-height: 1.5; opacity: 0.65; }}
  #legend {{
    position: absolute; bottom: 16px; left: 16px; z-index: 10;
    background: rgba(15,15,25,0.85); backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 12px;
    padding: 10px 14px; font-size: 11px;
  }}
  #legend span {{ margin-right: 12px; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 3px; vertical-align: middle; }}
</style>
</head>
<body>

<div id="sidebar">
  <h1>Scenes</h1>
  <div id="scene-list"></div>
  <div class="controls">
    <label>Point size <input type="range" id="ptSize" min="0.5" max="6" step="0.5" value="2"></label>
    <label><input type="checkbox" id="showCams" checked> Show cameras</label>
    <label><input type="checkbox" id="showPts" checked> Show points</label>
  </div>
</div>

<div id="canvas-wrap">
  <div id="info"><h2 id="scene-title">Select a scene</h2><p id="scene-desc">Click a scene on the left</p></div>
  <div id="legend">
    <span><span class="dot" style="background:#ff6b6b"></span>X</span>
    <span><span class="dot" style="background:#51cf66"></span>Y</span>
    <span><span class="dot" style="background:#339af0"></span>Z</span>
    <span><span class="dot" style="background:#ffd43b"></span>Path</span>
    <span><span class="dot" style="background:#fff;opacity:0.6"></span>Objects</span>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const ALL_SCENES = {all_scenes_json};

const canvasWrap = document.getElementById('canvas-wrap');
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
canvasWrap.appendChild(renderer.domElement);

const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 500);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.08;

const scene3d = new THREE.Scene();
scene3d.background = new THREE.Color(0x0a0a0f);
scene3d.add(new THREE.AmbientLight(0x404060, 0.5));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.6);
dirLight.position.set(5, 10, 7); scene3d.add(dirLight);

const palette = [0x4dabf7,0x69db7c,0xffa94d,0xff6b9d,0xcc5de8,0x20c997,0xffd43b,0xff8787,0x748ffc,0x38d9a9];

let camGroup = null, ptsGroup = null;

function clearScene() {{
  if (camGroup) {{ scene3d.remove(camGroup); camGroup = null; }}
  if (ptsGroup) {{ scene3d.remove(ptsGroup); ptsGroup = null; }}
  scene3d.children.filter(c => c.userData._helper).forEach(c => scene3d.remove(c));
}}

function buildCameras(data) {{
  const group = new THREE.Group();
  const poses = data.poses, intr = data.intrinsics;
  const fx = intr[0][0], fy = intr[1][1];
  const aspect = (fx > 0 && fy > 0) ? (data.img_w / fx) / (data.img_h / fy) : data.img_w / data.img_h;
  const fS = 0.15, hW = fS*0.5*aspect, hH = fS*0.5, fZ = fS;
  const corners = [[-hW,-hH,fZ],[hW,-hH,fZ],[hW,hH,fZ],[-hW,hH,fZ]].map(c=>new THREE.Vector3(...c));
  const positions = [];

  for (let i = 0; i < poses.length; i++) {{
    const m = poses[i];
    const mat = new THREE.Matrix4().set(m[0][0],m[0][1],m[0][2],m[0][3],m[1][0],m[1][1],m[1][2],m[1][3],m[2][0],m[2][1],m[2][2],m[2][3],m[3][0],m[3][1],m[3][2],m[3][3]);
    const pos = new THREE.Vector3().setFromMatrixPosition(mat);
    positions.push(pos.clone());
    const g = new THREE.Group(); g.applyMatrix4(mat);
    const col = palette[i % palette.length];
    const lm = new THREE.LineBasicMaterial({{ color: col }});
    for (const c of corners) g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),c]), lm));
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([...corners,corners[0]]), lm));
    const pg = new THREE.PlaneGeometry(hW*2,hH*2);
    g.add(new THREE.Mesh(pg, new THREE.MeshBasicMaterial({{color:col,transparent:true,opacity:0.1,side:THREE.DoubleSide}})));
    g.children[g.children.length-1].position.set(0,0,fZ);
    const al = fS*0.35;
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(al,0,0)]),new THREE.LineBasicMaterial({{color:0xff6b6b}})));
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(0,al,0)]),new THREE.LineBasicMaterial({{color:0x51cf66}})));
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(0,0,al)]),new THREE.LineBasicMaterial({{color:0x339af0}})));
    // label
    const cv = document.createElement('canvas'); cv.width=64; cv.height=32;
    const ctx = cv.getContext('2d'); ctx.fillStyle='#000'; ctx.fillRect(0,0,64,32);
    ctx.font='bold 18px monospace'; ctx.fillStyle='#fff'; ctx.textAlign='center'; ctx.fillText(i.toString(),32,22);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({{map:new THREE.CanvasTexture(cv),transparent:true,opacity:0.85}}));
    sp.scale.set(0.1,0.05,1); sp.position.set(0,-hH-0.03,fZ); g.add(sp);
    group.add(g);
  }}
  if (positions.length > 1) {{
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(positions), new THREE.LineBasicMaterial({{color:0xffd43b,transparent:true,opacity:0.5}})));
    const sg = new THREE.SphereGeometry(0.012,6,6);
    for (let i=0;i<positions.length;i++) {{
      const s=new THREE.Mesh(sg,new THREE.MeshBasicMaterial({{color:palette[i%palette.length]}}));
      s.position.copy(positions[i]); group.add(s);
    }}
  }}
  return {{ group, positions }};
}}

function buildPoints(data) {{
  const group = new THREE.Group();
  if (!data.points || data.points.length === 0) return group;

  const pts = data.points;  // flat array: [x,y,z, r,g,b, ...]
  const count = pts.length / 6;
  const posArr = new Float32Array(count * 3);
  const colArr = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {{
    posArr[i*3]   = pts[i*6];
    posArr[i*3+1] = pts[i*6+1];
    posArr[i*3+2] = pts[i*6+2];
    colArr[i*3]   = pts[i*6+3];
    colArr[i*3+1] = pts[i*6+4];
    colArr[i*3+2] = pts[i*6+5];
  }}
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  const mat = new THREE.PointsMaterial({{ size: 0.008, vertexColors: true, sizeAttenuation: true }});
  const cloud = new THREE.Points(geo, mat);
  cloud.userData._pointCloud = true;
  group.add(cloud);
  return group;
}}

function buildScene(data) {{
  clearScene();
  const grid = new THREE.GridHelper(10, 20, 0x222233, 0x181825);
  grid.userData._helper = true; scene3d.add(grid);
  const axes = new THREE.AxesHelper(0.5);
  axes.userData._helper = true; scene3d.add(axes);

  const {{ group: cg, positions }} = buildCameras(data);
  camGroup = cg; scene3d.add(camGroup);
  camGroup.visible = document.getElementById('showCams').checked;

  ptsGroup = buildPoints(data);
  scene3d.add(ptsGroup);
  ptsGroup.visible = document.getElementById('showPts').checked;

  // fit camera
  const box = new THREE.Box3();
  for (const p of positions) box.expandByPoint(p);
  // also include point cloud bounds
  if (data.points && data.points.length > 0) {{
    const count = data.points.length / 6;
    for (let i = 0; i < Math.min(count, 5000); i++) {{
      box.expandByPoint(new THREE.Vector3(data.points[i*6], data.points[i*6+1], data.points[i*6+2]));
    }}
  }}
  const center = new THREE.Vector3(); box.getCenter(center);
  controls.target.copy(center);
  const sz = box.getSize(new THREE.Vector3()).length() || 2;
  camera.position.copy(center).add(new THREE.Vector3(sz*0.8, sz*0.5, sz*0.8));
}}

// ── Controls ──
document.getElementById('ptSize').addEventListener('input', (e) => {{
  if (!ptsGroup) return;
  ptsGroup.traverse(c => {{ if (c.userData._pointCloud) c.material.size = parseFloat(e.target.value) * 0.004; }});
}});
document.getElementById('showCams').addEventListener('change', (e) => {{ if (camGroup) camGroup.visible = e.target.checked; }});
document.getElementById('showPts').addEventListener('change', (e) => {{ if (ptsGroup) ptsGroup.visible = e.target.checked; }});

// ── Sidebar ──
const listEl = document.getElementById('scene-list');
const titleEl = document.getElementById('scene-title');
const descEl = document.getElementById('scene-desc');
let activeBtn = null;

Object.keys(ALL_SCENES).forEach((key, idx) => {{
  const btn = document.createElement('button');
  btn.className = 'scene-btn';
  const d = ALL_SCENES[key];
  const nPts = d.points ? (d.points.length / 6) : 0;
  btn.innerHTML = key + '<span class="meta">' + d.n_frames + 'c' + (nPts > 0 ? ' · ' + (nPts/1000).toFixed(0) + 'k pts' : '') + '</span>';
  btn.addEventListener('click', () => {{
    if (activeBtn) activeBtn.classList.remove('active');
    btn.classList.add('active'); activeBtn = btn;
    titleEl.textContent = key;
    descEl.textContent = d.n_frames + ' cameras' + (nPts > 0 ? ' · ' + nPts.toLocaleString() + ' points' : '') + ' · Drag to orbit · Scroll to zoom';
    buildScene(d);
  }});
  listEl.appendChild(btn);
  if (idx === 0) btn.click();
}});

// ── Resize ──
function onResize() {{
  const w = canvasWrap.clientWidth, h = canvasWrap.clientHeight;
  camera.aspect = w / h; camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}}
window.addEventListener('resize', onResize);
new ResizeObserver(onResize).observe(canvasWrap);
onResize();

(function animate() {{ requestAnimationFrame(animate); controls.update(); renderer.render(scene3d, camera); }})();
</script>
</body>
</html>"""


def unproject_objects_to_world(scene_data, max_points_per_scene=80000):
    """
    For each frame, unproject masked object pixels to world-space 3D points
    using depth/pointmaps + extrinsics.

    Returns flat list: [x,y,z, r,g,b, ...] with colors normalised to [0,1].
    """
    images = scene_data["images"]             # [N, H, W, 3] uint8
    extrinsics = scene_data["extrinsics"]     # [N, 4, 4] world-to-camera (DA3 convention)
    intrinsics = scene_data["intrinsics"]     # [3, 3]
    mask_dict = scene_data.get("mask", {})
    depths = scene_data.get("depths", None)   # [N, H, W]
    pointmaps = scene_data.get("pointmaps", None)  # [N, 3, H, W]
    n_frames = images.shape[0]
    H, W = images.shape[1], images.shape[2]

    if depths is None and pointmaps is None:
        return []

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    all_pts = []   # (M, 3)
    all_cols = []  # (M, 3)

    for fidx in range(n_frames):
        frame_objs = mask_dict.get(fidx, {})
        if not frame_objs:
            continue

        # Build combined foreground mask (exclude ground/hand/robot)
        fg_mask = np.zeros((H, W), dtype=bool)
        for oid, obj in frame_objs.items():
            name = obj["name"].lower()
            if name in ("ground", "hand", "robot"):
                continue
            fg_mask |= obj["mask"].astype(bool)

        if not fg_mask.any():
            continue

        # Get 3D points in camera space
        if pointmaps is not None:
            pm = pointmaps[fidx]  # (3, H, W)
            pts_cam = pm[:, fg_mask].T  # (M, 3)
        else:
            depth = depths[fidx]  # (H, W)
            vs, us = np.where(fg_mask)
            z = depth[vs, us]
            valid = z > 0
            vs, us, z = vs[valid], us[valid], z[valid]
            x = (us - cx) * z / fx
            y = (vs - cy) * z / fy
            pts_cam = np.stack([x, y, z], axis=1)  # (M, 3)
            # update fg_mask indices for color extraction
            fg_mask_valid = np.zeros_like(fg_mask)
            fg_mask_valid[vs, us] = True
            fg_mask = fg_mask_valid

        # Transform to world space: p_world = C2W @ p_cam
        ext = extrinsics[fidx]  # (4, 4) world-to-camera (DA3 convention)
        if ext.shape == (3, 4):
            w2c = np.eye(4, dtype=ext.dtype)
            w2c[:3, :4] = ext
        else:
            w2c = ext
        c2w = np.linalg.inv(w2c)  # invert w2c → c2w
        R = c2w[:3, :3]
        t = c2w[:3, 3]
        pts_world = (R @ pts_cam.T).T + t  # (M, 3)

        # Convert OpenCV world (Y-down, Z-forward) → glTF/Three.js (Y-up, Z-backward)
        pts_world[:, 1] *= -1
        pts_world[:, 2] *= -1

        # Colors
        colors = images[fidx][fg_mask].astype(np.float32) / 255.0  # (M, 3)

        all_pts.append(pts_world.astype(np.float32))
        all_cols.append(colors)

    if len(all_pts) == 0:
        return []

    pts = np.concatenate(all_pts, axis=0)
    cols = np.concatenate(all_cols, axis=0)

    # Subsample if too many points
    if len(pts) > max_points_per_scene:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pts), max_points_per_scene, replace=False)
        pts = pts[idx]
        cols = cols[idx]

    # Interleave to flat list [x,y,z,r,g,b, ...]
    combined = np.hstack([pts, cols])  # (M, 6)
    return combined.ravel().tolist()


def main():
    parser = argparse.ArgumentParser(description="Visualize camera poses + object point clouds from all scene.pkl")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--base_dir", type=str, default=None)
    parser.add_argument("--max_points", type=int, default=80000, help="Max points per scene")
    args = parser.parse_args()

    base_dir = Path(args.base_dir) if args.base_dir else Path.cwd()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    all_scenes = {}
    for key in cfg["keys"]:
        scene_pkl = base_dir / "outputs" / key / "scene" / "scene.pkl"
        if not scene_pkl.exists():
            print(f"[Skip] {key}")
            continue

        with open(scene_pkl, "rb") as f:
            data = pickle.load(f)

        ext = data["extrinsics"]
        intr = data.get("intrinsics", np.eye(3))
        n = ext.shape[0]
        img_h = data.get("height", data["images"].shape[1] if "images" in data else 480)
        img_w = data.get("width", data["images"].shape[2] if "images" in data else 640)

        if ext.shape[1:] == (3, 4):
            e4 = np.zeros((n, 4, 4), dtype=ext.dtype)
            e4[:, :3, :4] = ext; e4[:, 3, 3] = 1.0
            ext = e4
            data["extrinsics"] = ext

        # Unproject object points
        points_flat = unproject_objects_to_world(data, max_points_per_scene=args.max_points)
        n_pts = len(points_flat) // 6

        # Convert w2c → c2w, then apply OpenCV → glTF coordinate transform
        c2w_all = np.linalg.inv(ext)  # (N, 4, 4) camera-to-world (OpenCV coords)
        # Apply CV→GL: flip Y and Z axes
        cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
        c2w_gl = cv_to_gl @ c2w_all  # (N, 4, 4) in glTF/Three.js coords

        all_scenes[key] = {
            "poses": c2w_gl.tolist(),
            "intrinsics": intr.tolist(),
            "n_frames": n,
            "img_w": int(img_w),
            "img_h": int(img_h),
            "points": points_flat,
        }
        print(f"[OK] {key}: {n} frames, {n_pts:,} object points")

    html = HTML_TEMPLATE.format(all_scenes_json=json.dumps(all_scenes))
    out_path = base_dir / "outputs" / "camera_poses_all.html"
    with open(out_path, "w") as f:
        f.write(html)
    print(f"\nSaved: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
