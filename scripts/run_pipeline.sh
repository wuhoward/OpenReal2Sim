#!/usr/bin/env bash
# =============================================================================
# OpenReal2Sim — Batch Pipeline
# =============================================================================
# Usage:
#   bash scripts/run_pipeline.sh \
#       --input-dir  /path/to/input_npz_dir \
#       --output-dir /path/to/output_dir \
#       [--run-simulation]   # default: false
#       [--start-stage 1]    # default: 1 (start from step 1)
#       [--gpu 0]            # default: 0
#
# Each .npz file in --input-dir is one scene.  All pipeline scripts now
# handle NPZ loading, scene.pkl setup, and symlink creation internally,
# so this script is a thin orchestrator that just invokes them in order.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_BIN="${HOME}/miniforge3/bin/conda"

INPUT_DIR=""
OUTPUT_DIR=""
RUN_SIMULATION=false
START_STAGE=1
GPU="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-dir)      INPUT_DIR="$2";  shift 2 ;;
        --output-dir)     OUTPUT_DIR="$2"; shift 2 ;;
        --run-simulation) RUN_SIMULATION=true; shift ;;
        --start-stage)    START_STAGE="$2"; shift 2 ;;
        --gpu)            GPU="$2"; shift 2 ;;
        --help|-h) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "[Error] Unknown argument: $1"; exit 1 ;;
    esac
done

if [[ -z "$INPUT_DIR" || -z "$OUTPUT_DIR" ]]; then
    echo "[Error] --input-dir and --output-dir are required."
    exit 1
fi

NPZ_ARGS="--input-dir '${INPUT_DIR}' --output-dir '${OUTPUT_DIR}' --gpu ${GPU}"

echo "=================================================================="
echo "  OpenReal2Sim Batch Pipeline"
echo "  Input dir  : ${INPUT_DIR}"
echo "  Output dir : ${OUTPUT_DIR}"
echo "  Start stage: ${START_STAGE}"
echo "  GPU        : ${GPU}"
echo "  Simulation : ${RUN_SIMULATION}"
echo "=================================================================="

# ---------------------------------------------------------------------------
# Step 1: Inpainting  (Docker: openreal2sim)
# ---------------------------------------------------------------------------
if [[ "${START_STAGE}" -le 1 ]]; then
    echo ""
    echo "[Step 1] Inpainting — docker openreal2sim"
    HOST_UID=$(id -u) HOST_GID=$(id -g) \
        docker compose -p "${USER}" -f "${REPO_ROOT}/docker/compose.yml" \
        run --rm openreal2sim bash -c \
        "cd /app && python openreal2sim/preprocess/preprocess_manager.py \
            ${NPZ_ARGS} --stage=inpainting"
else
    echo ""
    echo "[Step 1] Skipped (--start-stage=${START_STAGE})"
fi

# ---------------------------------------------------------------------------
# Step 2: Depth prediction with Prior-Depth-Anything  (Conda: priorda)
# ---------------------------------------------------------------------------
if [[ "${START_STAGE}" -le 2 ]]; then
    echo ""
    echo "[Step 2] Depth prediction (PriorDA) — conda priorda"
    "${CONDA_BIN}" run -n priorda --no-capture-output bash -c \
        "cd '${REPO_ROOT}' && python openreal2sim/preprocess/depth_prediction_priorda.py \
            ${NPZ_ARGS}"
else
    echo ""
    echo "[Step 2] Skipped (--start-stage=${START_STAGE})"
fi

# ---------------------------------------------------------------------------
# Step 3: Object mesh generation with MV-SAM3D  (Conda: sam3d-objects)
# ---------------------------------------------------------------------------
if [[ "${START_STAGE}" -le 3 ]]; then
    echo ""
    echo "[Step 3] Object mesh generation (MV-SAM3D) — conda sam3d-objects"
    "${CONDA_BIN}" run -n sam3d-objects --no-capture-output bash -c \
        "cd '${REPO_ROOT}' && python openreal2sim/reconstruction/modules/object_mesh_generation_sam3d.py \
            ${NPZ_ARGS}"
else
    echo ""
    echo "[Step 3] Skipped (--start-stage=${START_STAGE})"
fi

# ---------------------------------------------------------------------------
# Step 4: Reconstruction agent  (Docker: openreal2sim)
# ---------------------------------------------------------------------------
if [[ "${START_STAGE}" -le 4 ]]; then
    echo ""
    echo "[Step 4] Reconstruction agent — docker openreal2sim"
    HOST_UID=$(id -u) HOST_GID=$(id -g) \
        docker compose -p "${USER}" -f "${REPO_ROOT}/docker/compose.yml" \
        run --rm openreal2sim bash -c \
        "cd /app && python openreal2sim/reconstruction/recon_agent.py \
            ${NPZ_ARGS} --stage 'background_point_inpainting,background_mesh_generation,scenario_construction,scenario_fdpose_optimization,scenario_collision_optimization'"
else
    echo ""
    echo "[Step 4] Skipped (--start-stage=${START_STAGE})"
fi

# ---------------------------------------------------------------------------
# Step 5 (optional): MuJoCo simulation pipeline  (Docker: mujoco)
# ---------------------------------------------------------------------------
if [[ "${START_STAGE}" -le 5 ]]; then
    if [[ "${RUN_SIMULATION}" == "true" ]]; then
        echo ""
        echo "[Step 5] Simulation pipeline — docker mujoco"
        MUJOCO_TOOLS="openreal2sim/simulation/mujoco/tools"

        # Iterate scenes for the mujoco tools (they take --scene-name individually)
        for npz_path in "${INPUT_DIR}"/*.npz; do
            scene_name="$(basename "${npz_path}" .npz)"
            echo "  [mujoco] Scene: ${scene_name}"

            for script in simplify_scene.py glb_to_mjcf.py fuse_scene.py; do
                # simplify_scene and fuse_scene need --scene-name; glb_to_mjcf reads
                # from scene.json which is keyed by scene_name already
                if [[ "$script" == "glb_to_mjcf.py" ]]; then
                    scene_arg="--scene-name '${scene_name}' --outputs-root '${OUTPUT_DIR}'"
                else
                    scene_arg="--scene-name '${scene_name}' --outputs-root '${OUTPUT_DIR}'"
                fi

                docker compose -p "${USER}" -f "${REPO_ROOT}/docker/compose.yml" \
                    run --rm mujoco bash -c \
                    "cd /app && python ${MUJOCO_TOOLS}/${script} ${scene_arg}"
            done
        done
    else
        echo ""
        echo "[Step 5] Simulation skipped (pass --run-simulation to enable)"
    fi
else
    echo ""
    echo "[Step 5] Skipped (--start-stage=${START_STAGE})"
fi

echo ""
echo "=================================================================="
echo "  Pipeline complete. Outputs in: ${OUTPUT_DIR}"
echo "=================================================================="
