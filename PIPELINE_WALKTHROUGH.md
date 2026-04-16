# OpenReal2Sim — Full Pipeline Summary

## Input: Videos

## Stage 1 — Inpainting

- Removes segmented objects and inpaints backgrounds for every frame with ObjectClear.

---

## Stage 2 — Depth and Camera Prediction

- Metric depth + camera tracking from videos with MapAnything
- The final result of the preprocessing stage is a serialized file at outputs/{key_name}/scene/scene.pkl containing all necessary motion and geometry data for the reconstruction agent
:
Images: [N, H, W, 3] (uint8)
Depths: [N, H, W] (float, predicted metric depths)
Intrinsics: [3, 3] (camera parameters)
Extrinsics: [N, 4, 4] (camera-to-world transforms)

---
## Stage 3 — Mesh Generation

### 3a. Background Mesh Generation
[background_mesh_generation.py](file:///home/haoningwu_google_com/OpenReal2Sim/openreal2sim/reconstruction/modules/background_mesh_generation.py)

- Converts background point cloud → textured mesh with collision geometry
- Two modes: **grid-based** (structured H×W pointmap) or **Poisson** (unstructured)
- Adds thickness below the mesh surface for physical simulation

### 3b. Object Mesh Generation
[object_mesh_generation.py](file:///home/haoningwu_google_com/OpenReal2Sim/openreal2sim/reconstruction/modules/object_mesh_generation.py)

- Extracts per-object RGBA crops from all frames
- Feeds crops to a generative 3D pipeline for shape + texture
- **Key libs:** **Hunyuan3D-2**

## Stage 4. Scenario Construction

- Registers reconstructed object meshes to the point cloud using ICP/mesh-other alignment
- Applies gravity alignment (rotates scene so ground normal → +Z)
- Exports registered `.glb` files and computes camera intrinsics/extrinsics in sim frame
- **Key libs:** **trimesh** (registration, ICP, mesh transforms), **Open3D** (point cloud, mesh simplification), **transforms3d** (quaternions, axis-angle)


---

## Stage 5 — Simulation

Supports three simulators: **MuJoCo**, **IsaacLab**, **ManiSkill**. MuJoCo is the primary pipeline.

### MuJoCo Pipeline

#### Asset Building
[mujoco_asset_builder/](file:///home/haoningwu_google_com/OpenReal2Sim/openreal2sim/simulation/mujoco/mujoco_asset_builder)

- `processing.py` — converts `.glb` → `.obj` + materials, runs convex decomposition (**CoACD**)
- `mjcf_builder.py` — generates per-object MJCF XML from mesh + materials
- **Key libs:** **mujoco** (model compilation), **lxml** (XML building), **trimesh**, **CoACD**

#### Scene Fusion
[scene_fusion.py](file:///home/haoningwu_google_com/OpenReal2Sim/openreal2sim/simulation/mujoco/utils/scene_fusion.py) + [fuse_scene.py](file:///home/haoningwu_google_com/OpenReal2Sim/openreal2sim/simulation/mujoco/tools/fuse_scene.py)

- Merges environment XML (lights, ground, skybox) with reconstructed object/background assets into a final `scene.xml`
- Optionally includes robot (Franka Panda) via `--include-robot` flag
- Configures physics parameters (timestep, solver, contact), default classes, materials
- Sets object inertia as `mass × inertia_scale`, attaches `freejoint` + damping
- Inserts camera from reconstructed intrinsics/extrinsics
- **Key libs:** Python `xml.etree.ElementTree`, **mujoco** (model compilation), **tyro** (CLI), **loguru**
