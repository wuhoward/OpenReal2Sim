#!/usr/bin/env python3
"""
sysid_collision.py — System Identification for a synthetic collision scene.

Creates a MuJoCo scene where a small dense cube collides with a larger light cube,
then uses MuJoCo's System Identification Toolbox (sysid) to recover the mass and
center-of-mass of each body from framepos / framequat sensor observations.

Usage:
    MUJOCO_GL=osmesa python openreal2sim/simulation/mujoco/tools/sysid_collision.py \\
        --output /tmp/sysid_test \\
        --small-mass 1.5 \\
        --large-mass 0.3 \\
        --duration 2.0 \\
        --verbose
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Use software rendering if no display is available (same pattern as record_video.py).
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import imageio
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

import mujoco
import mujoco.rollout as rollout_lib
from mujoco import sysid


# ---------------------------------------------------------------------------
# Scene construction helpers
# ---------------------------------------------------------------------------

def _build_spec(
    small_mass: float,
    large_mass: float,
    small_com: list[float],
    large_com: list[float],
    timestep: float = 0.002,
) -> mujoco.MjSpec:
    """Build an MjSpec for the two-cube collision scene.

    Small cube starts to the left with a positive X velocity; large cube sits
    at the origin.  Both have freejoints so they can translate and rotate
    freely.  Each body has one framepos and one framequat sensor.
    """
    spec = mujoco.MjSpec()
    spec.option.timestep = timestep
    spec.option.gravity = [0.0, 0.0, -9.81]

    # Ground plane
    ground = spec.worldbody.add_geom()
    ground.type = mujoco.mjtGeom.mjGEOM_PLANE
    ground.size = [3.0, 3.0, 0.1]
    ground.pos = [0.0, 0.0, 0.0]
    ground.rgba = [0.8, 0.8, 0.8, 1.0]
    ground.name = "ground"

    # Small, dense cube (the projectile).
    # We set inertial properties directly on the MjsBody struct fields:
    #   body.mass     — scalar mass
    #   body.ipos     — CoM offset in body frame  (mapped from mjsBody.ipos[])
    #   body.inertia  — diagonal inertia in inertial frame (mapped from mjsBody.inertia[])
    small_body = spec.worldbody.add_body()
    small_body.name = "small_cube"
    # Start close enough that the collision happens (~0.07 s) before either cube
    # lands on the ground (~0.13 s fall time from z=0.15), so the impact is a
    # clean mid-air face-to-face hit and the large cube can freely accelerate away.
    small_body.pos = [-0.3, 0.0, 0.15]
    small_body.mass = small_mass
    small_body.ipos = list(small_com)
    r_s = 0.04  # half-size of small cube
    i_s = small_mass * (r_s ** 2) / 6.0
    small_body.inertia = [i_s, i_s, i_s]

    small_joint = small_body.add_joint()
    small_joint.name = "small_cube_freejoint"
    small_joint.type = mujoco.mjtJoint.mjJNT_FREE

    small_geom = small_body.add_geom()
    small_geom.type = mujoco.mjtGeom.mjGEOM_BOX
    small_geom.size = [r_s, r_s, r_s]
    small_geom.rgba = [0.8, 0.2, 0.2, 1.0]  # red
    small_geom.name = "small_geom"

    # Large, light cube (the target)
    large_body = spec.worldbody.add_body()
    large_body.name = "large_cube"
    large_body.pos = [0.0, 0.0, 0.15]   # same height as small cube → clean mid-air collision
    large_body.mass = large_mass
    large_body.ipos = list(large_com)
    r_l = 0.08  # half-size of large cube
    i_l = large_mass * (r_l ** 2) / 6.0
    large_body.inertia = [i_l, i_l, i_l]

    large_joint = large_body.add_joint()
    large_joint.name = "large_cube_freejoint"
    large_joint.type = mujoco.mjtJoint.mjJNT_FREE

    large_geom = large_body.add_geom()
    large_geom.type = mujoco.mjtGeom.mjGEOM_BOX
    large_geom.size = [r_l, r_l, r_l]
    large_geom.rgba = [0.2, 0.4, 0.8, 1.0]  # blue
    large_geom.name = "large_geom"


    # Sensors — framepos and framequat for each body
    for body_name in ("small_cube", "large_cube"):
        fps = spec.add_sensor()
        fps.name = f"{body_name}_pos"
        fps.type = mujoco.mjtSensor.mjSENS_FRAMEPOS
        fps.objtype = mujoco.mjtObj.mjOBJ_BODY
        fps.objname = body_name

        fq = spec.add_sensor()
        fq.name = f"{body_name}_quat"
        fq.type = mujoco.mjtSensor.mjSENS_FRAMEQUAT
        fq.objtype = mujoco.mjtObj.mjOBJ_BODY
        fq.objname = body_name

    return spec


def _set_initial_velocity(data: mujoco.MjData, model: mujoco.MjModel, vx: float = 3.5) -> None:
    """Give the small cube an initial velocity towards the large cube (+X direction).

    Default 3.5 m/s gives a collision at ~0.07 s, before either cube hits the ground
    from the z=0.15 start height (~0.13 s fall time).
    """
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "small_cube_freejoint")
    dof_adr = model.jnt_dofadr[jnt_id]
    data.qvel[dof_adr] = vx   # translational X velocity


# ---------------------------------------------------------------------------
# Ground-truth rollout
# ---------------------------------------------------------------------------

def run_ground_truth(
    spec: mujoco.MjSpec,
    duration: float,
    initial_velocity: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, mujoco.MjModel]:
    """Simulate the true model and return (state, sensor, times, model)."""
    model = spec.compile()
    data = mujoco.MjData(model)

    _set_initial_velocity(data, model, vx=initial_velocity)
    mujoco.mj_forward(model, data)

    n_steps = int(duration / model.opt.timestep)
    t = np.arange(n_steps) * model.opt.timestep

    # No actuators → zero control
    ctrl = np.zeros((n_steps - 1, model.nu))

    initial_state = sysid.create_initial_state(model, data.qpos, data.qvel, data.act)

    state_batch, sensor_batch = rollout_lib.rollout(model, data, initial_state, ctrl)
    state = np.squeeze(state_batch, axis=0)   # (n_steps-1, nstate+1)
    sensor = np.squeeze(sensor_batch, axis=0) # (n_steps-1, nsensor)
    times = state[:, 0]

    return state, sensor, times, model


# ---------------------------------------------------------------------------
# Video recording
# ---------------------------------------------------------------------------

def record_video(
    spec: mujoco.MjSpec,
    state: np.ndarray,
    output_path: Path,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
) -> None:
    """Render and save a video of the ground-truth rollout."""
    model = spec.compile()
    data = mujoco.MjData(model)

    logger.info(f"Recording video → {output_path}")
    frames = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        nq = model.nq
        nv = model.nv
        na = model.na
        for step_state in state:
            # Unpack state: index 0 is time, rest is the concatenated state vector
            # state vector layout: [time, qpos..., qvel..., act...]
            data.time = step_state[0]
            data.qpos[:] = step_state[1 : 1 + nq]
            data.qvel[:] = step_state[1 + nq : 1 + nq + nv]
            if na > 0:
                data.act[:] = step_state[1 + nq + nv : 1 + nq + nv + na]
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=-1)  # free/default camera
            frames.append(renderer.render())

    # Sub-sample to target fps
    sim_fps = 1.0 / model.opt.timestep
    step = max(1, int(sim_fps / fps))
    frames = frames[::step]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(output_path), fps=fps, format="mp4", codec="libx264", pixelformat="yuv420p"
    ) as writer:
        for frame in frames:
            writer.append_data(frame)
    logger.info(f"Video saved ({len(frames)} frames @ {fps} fps)")


# ---------------------------------------------------------------------------
# System Identification
# ---------------------------------------------------------------------------

def _make_modifier(body_name: str, attr: str):
    """Return a modifier callable that updates mass or CoM on the MjsBody.

    Uses the correct MjSpec named-access API:
      spec.body(name)  → MjsBody  (body struct fields: .mass, .ipos, .inertia)
    """
    def modifier(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
        body = spec.body(body_name)   # MjSpec.body(name) — named accessor
        if attr == "mass":
            body.mass = float(param.value[0])
        elif attr == "com":
            body.ipos = param.value.tolist()   # ipos = CoM offset in body frame
    return modifier


def build_params(
    small_mass_init: float,
    large_mass_init: float,
    small_com_init: list[float],
    large_com_init: list[float],
    # Physical bounds
    mass_min: float = 0.01,
    mass_max: float = 20.0,
    com_range: float = 0.06,
) -> sysid.ParameterDict:
    """Create the ParameterDict with initial (guessed) values."""
    params = sysid.ParameterDict()

    for body_name, mass_init, com_init in [
        ("small_cube", small_mass_init, small_com_init),
        ("large_cube", large_mass_init, large_com_init),
    ]:
        params.add(sysid.Parameter(
            f"{body_name}_mass",
            nominal=mass_init,
            min_value=mass_min,
            max_value=mass_max,
            modifier=_make_modifier(body_name, "mass"),
        ))
        params.add(sysid.Parameter(
            f"{body_name}_com",
            nominal=np.array(com_init, dtype=float),
            min_value=np.full(3, -com_range),
            max_value=np.full(3, com_range),
            modifier=_make_modifier(body_name, "com"),
        ))

    return params


def run_sysid(
    spec: mujoco.MjSpec,
    state_gt: np.ndarray,
    sensor_gt: np.ndarray,
    times: np.ndarray,
    params: sysid.ParameterDict,
    ctrl: np.ndarray,
    verbose: bool = True,
) -> tuple[sysid.ParameterDict, object]:
    """Run system identification and return (opt_params, opt_result)."""
    model = spec.compile()
    data = mujoco.MjData(model)

    nq = model.nq
    initial_state_packed = sysid.create_initial_state(
        model,
        state_gt[0, 1 : 1 + nq],
        state_gt[0, 1 + nq : 1 + nq + model.nv],
        np.zeros(model.na),
    )

    sensor_ts = sysid.TimeSeries.from_names(times, sensor_gt, model)
    control_ts = sysid.TimeSeries(times, ctrl[: len(times)])

    ms = sysid.ModelSequences(
        "collision",
        spec,
        "ground_truth",
        initial_state_packed,
        control_ts,
        sensor_ts,
    )

    residual_fn = sysid.build_residual_fn(models_sequences=[ms])

    logger.info("Running sysid optimizer …")
    opt_params, opt_result = sysid.optimize(
        initial_params=params,
        residual_fn=residual_fn,
        optimizer="mujoco",
        verbose=verbose,
    )
    return opt_params, opt_result, residual_fn, ms


# ---------------------------------------------------------------------------
# Comparison rollout (initial vs optimized)
# ---------------------------------------------------------------------------

def rollout_with_params(
    spec: mujoco.MjSpec,
    params: sysid.ParameterDict,
    initial_state_packed: np.ndarray,
    ctrl: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply params to spec, compile, roll out, return (state, sensor)."""
    # Apply all modifiers
    for param in params.values():
        param.modifier(spec, param)
    model = spec.compile()
    data = mujoco.MjData(model)
    state_b, sensor_b = rollout_lib.rollout(
        model, data, initial_state_packed, ctrl[:n_steps - 1]
    )
    return np.squeeze(state_b, 0), np.squeeze(sensor_b, 0)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _get_sensor_columns(model: mujoco.MjModel, name: str) -> list[int]:
    """Return the column indices in the sensor array for sensor `name`."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sid == -1:
        raise ValueError(f"Sensor '{name}' not found in model")
    adr = model.sensor_adr[sid]
    dim = model.sensor_dim[sid]
    return list(range(adr, adr + dim))


def plot_comparison(
    model: mujoco.MjModel,
    times: np.ndarray,
    sensor_gt: np.ndarray,
    sensor_init: np.ndarray,
    sensor_opt: np.ndarray,
    body_name: str,
    output_path: Path,
) -> None:
    """Save a comparison figure showing GT vs initial vs optimized sensor data."""
    pos_cols = _get_sensor_columns(model, f"{body_name}_pos")
    quat_cols = _get_sensor_columns(model, f"{body_name}_quat")
    n = min(len(times), sensor_gt.shape[0], sensor_init.shape[0], sensor_opt.shape[0])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(f"Sensor comparison — {body_name}", fontsize=13, fontweight="bold")

    # Position (XYZ)
    axis_labels = ["X", "Y", "Z"]
    colors_gt = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, col in enumerate(pos_cols):
        axes[0].plot(times[:n], sensor_gt[:n, col],
                     color=colors_gt[i], linewidth=2.0, label=f"GT {axis_labels[i]}")
        axes[0].plot(times[:n], sensor_init[:n, col],
                     color=colors_gt[i], linewidth=1.2, linestyle="--", alpha=0.6,
                     label=f"Init {axis_labels[i]}")
        axes[0].plot(times[:n], sensor_opt[:n, col],
                     color=colors_gt[i], linewidth=1.2, linestyle=":",
                     label=f"Opt {axis_labels[i]}")
    axes[0].set_ylabel("Position (m)")
    axes[0].legend(loc="upper right", fontsize=7, ncol=3)
    axes[0].grid(True, alpha=0.3)

    # Quaternion (w, x, y, z)
    quat_labels = ["w", "x", "y", "z"]
    colors_q = ["#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    for i, col in enumerate(quat_cols):
        axes[1].plot(times[:n], sensor_gt[:n, col],
                     color=colors_q[i], linewidth=2.0, label=f"GT {quat_labels[i]}")
        axes[1].plot(times[:n], sensor_init[:n, col],
                     color=colors_q[i], linewidth=1.2, linestyle="--", alpha=0.6,
                     label=f"Init {quat_labels[i]}")
        axes[1].plot(times[:n], sensor_opt[:n, col],
                     color=colors_q[i], linewidth=1.2, linestyle=":",
                     label=f"Opt {quat_labels[i]}")
    axes[1].set_ylabel("Quaternion")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(loc="upper right", fontsize=7, ncol=4)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Comparison plot saved → {output_path}")


def plot_residual(
    times: np.ndarray,
    sensor_gt: np.ndarray,
    sensor_init: np.ndarray,
    sensor_opt: np.ndarray,
    output_path: Path,
) -> None:
    """Save a residual (RMS error over time) plot comparing initial vs optimized."""
    n = min(len(times), sensor_gt.shape[0], sensor_init.shape[0], sensor_opt.shape[0])
    res_init = np.sqrt(np.mean((sensor_gt[:n] - sensor_init[:n]) ** 2, axis=1))
    res_opt  = np.sqrt(np.mean((sensor_gt[:n] - sensor_opt[:n])  ** 2, axis=1))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(times[:n], res_init, linewidth=1.5, color="#e74c3c", label="Initial params")
    ax.plot(times[:n], res_opt,  linewidth=1.5, color="#27ae60", label="Optimized params")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS sensor error")
    ax.set_title("Sensor residual: initial vs optimized")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Residual plot saved → {output_path}")


# ---------------------------------------------------------------------------
# Results summary
# ---------------------------------------------------------------------------

def save_results(
    output_path: Path,
    true_params: dict,
    init_params: dict,
    opt_params: sysid.ParameterDict,
    opt_result,
    files: dict[str, str],
) -> None:
    """Write a JSON results summary."""
    recovered = {}
    for name, param in opt_params.items():
        v = param.value.tolist()
        recovered[name] = v[0] if len(v) == 1 else v

    summary = {
        "true_parameters": true_params,
        "initial_parameters": init_params,
        "recovered_parameters": recovered,
        "optimizer": {
            "cost": float(opt_result.cost),
            "nit": int(opt_result.nit),
            "success": bool(opt_result.success),
            "message": str(opt_result.message),
        },
        "output_files": files,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Results JSON saved → {output_path}")

    # Pretty-print the key comparison table
    logger.info("\n" + "=" * 60)
    logger.info("PARAMETER RECOVERY SUMMARY")
    logger.info("=" * 60)
    for name in ("small_cube_mass", "large_cube_mass"):
        true_v  = true_params[name]
        init_v  = init_params[name]
        rec_v   = recovered[name]
        err_pct = abs(rec_v - true_v) / true_v * 100
        logger.info(f"  {name:20s}  true={true_v:.4f}  init={init_v:.4f}  "
                    f"recovered={rec_v:.4f}  err={err_pct:.2f}%")
    for name in ("small_cube_com", "large_cube_com"):
        true_v  = true_params[name]
        init_v  = init_params[name]
        rec_v   = recovered[name]
        logger.info(f"  {name:20s}  true={true_v}  init={init_v}  recovered={[f'{x:.4f}' for x in rec_v]}")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="System Identification for a two-cube MuJoCo collision scene.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=Path("./sysid_output"),
                        help="Output directory for all results.")
    parser.add_argument("--small-mass", type=float, default=1.5,
                        help="True mass of the small (dense) cube in kg.")
    parser.add_argument("--large-mass", type=float, default=0.3,
                        help="True mass of the large (light) cube in kg.")
    parser.add_argument("--small-com", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                        metavar=("X", "Y", "Z"),
                        help="True center-of-mass offset of the small cube.")
    parser.add_argument("--large-com", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                        metavar=("X", "Y", "Z"),
                        help="True center-of-mass offset of the large cube.")
    parser.add_argument("--duration", type=float, default=2.0,
                        help="Simulation duration in seconds.")
    parser.add_argument("--fps", type=int, default=30,
                        help="Frames per second for the output video.")
    parser.add_argument("--width", type=int, default=640,
                        help="Video frame width in pixels.")
    parser.add_argument("--height", type=int, default=480,
                        help="Video frame height in pixels.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for initial parameter perturbations.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print optimizer progress.")
    parser.add_argument("--video-only", action="store_true",
                        help="Only run Phase 1-2 (simulate + record video) then exit. "
                             "Useful for verifying the scene before running sysid.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_dir: Path = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("MuJoCo System Identification — Two-Cube Collision")
    logger.info("=" * 60)
    logger.info(f"Output directory : {output_dir}")
    logger.info(f"True small mass  : {args.small_mass} kg")
    logger.info(f"True large mass  : {args.large_mass} kg")
    logger.info(f"True small CoM   : {args.small_com}")
    logger.info(f"True large CoM   : {args.large_com}")
    logger.info(f"Duration         : {args.duration} s")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Phase 1: Build ground-truth spec and run simulation
    # ------------------------------------------------------------------
    logger.info("\n[Phase 1] Building ground-truth scene and simulating …")
    true_spec = _build_spec(
        small_mass=args.small_mass,
        large_mass=args.large_mass,
        small_com=args.small_com,
        large_com=args.large_com,
    )
    state_gt, sensor_gt, times, gt_model = run_ground_truth(
        true_spec, duration=args.duration
    )
    n_steps = len(times)
    logger.info(f"Ground-truth simulation: {n_steps} steps, {times[-1]:.3f} s")

    # ------------------------------------------------------------------
    # Phase 2: Record video
    # ------------------------------------------------------------------
    logger.info("\n[Phase 2] Recording ground-truth video …")
    video_path = output_dir / "simulation.mp4"
    record_video(
        true_spec,
        state_gt,
        video_path,
        fps=args.fps,
        width=args.width,
        height=args.height,
    )

    if args.video_only:
        logger.info("\n--video-only flag set. Stopping after video render.")
        logger.info(f"Video saved to: {video_path}")
        return

    # ------------------------------------------------------------------
    # Phase 3: Set up sysid parameters (perturbed initial guesses)
    # ------------------------------------------------------------------
    logger.info("\n[Phase 3] Setting up sysid parameters …")

    # Perturb initial guesses: mass ×/÷ 2, CoM shifted by up to 2 cm
    small_mass_init = args.small_mass * rng.uniform(1.5, 2.5)
    large_mass_init = args.large_mass * rng.uniform(1.5, 2.5)
    small_com_init  = (np.array(args.small_com) + rng.uniform(-0.02, 0.02, 3)).tolist()
    large_com_init  = (np.array(args.large_com) + rng.uniform(-0.02, 0.02, 3)).tolist()

    logger.info(f"  small_cube initial mass : {small_mass_init:.4f} kg  (true: {args.small_mass})")
    logger.info(f"  large_cube initial mass : {large_mass_init:.4f} kg  (true: {args.large_mass})")
    logger.info(f"  small_cube initial CoM  : {[f'{v:.4f}' for v in small_com_init]}  (true: {args.small_com})")
    logger.info(f"  large_cube initial CoM  : {[f'{v:.4f}' for v in large_com_init]}  (true: {args.large_com})")

    params = build_params(
        small_mass_init=small_mass_init,
        large_mass_init=large_mass_init,
        small_com_init=small_com_init,
        large_com_init=large_com_init,
    )

    # Build spec for sysid (starts at initial guesses, optimizer modifies it)
    sysid_spec = _build_spec(
        small_mass=small_mass_init,
        large_mass=large_mass_init,
        small_com=small_com_init,
        large_com=large_com_init,
    )

    # ------------------------------------------------------------------
    # Phase 4: Run sysid optimizer
    # ------------------------------------------------------------------
    logger.info("\n[Phase 4] Running system identification optimizer …")
    ctrl_zeros = np.zeros((n_steps, gt_model.nu))

    gt_model_for_pack = true_spec.compile()
    nq = gt_model_for_pack.nq
    nv = gt_model_for_pack.nv
    initial_state_packed = sysid.create_initial_state(
        gt_model_for_pack,
        state_gt[0, 1 : 1 + nq],
        state_gt[0, 1 + nq : 1 + nq + nv],
        np.zeros(gt_model_for_pack.na),
    )

    opt_params, opt_result, residual_fn, ms = run_sysid(
        sysid_spec,
        state_gt,
        sensor_gt,
        times,
        params,
        ctrl_zeros,
        verbose=args.verbose,
    )

    logger.info(f"Optimizer finished: success={opt_result.success}, "
                f"cost={opt_result.cost:.6f}, nit={opt_result.nit}")

    # ------------------------------------------------------------------
    # Phase 5: Comparison rollouts (initial params and optimized params)
    # ------------------------------------------------------------------
    logger.info("\n[Phase 5] Running comparison rollouts …")

    # Initial-params rollout
    init_spec = _build_spec(
        small_mass=small_mass_init,
        large_mass=large_mass_init,
        small_com=small_com_init,
        large_com=large_com_init,
    )
    init_model = init_spec.compile()
    init_data   = mujoco.MjData(init_model)
    _, sensor_init = rollout_lib.rollout(
        init_model, init_data, initial_state_packed, ctrl_zeros[:n_steps - 1]
    )
    sensor_init = np.squeeze(sensor_init, 0)

    # Optimized-params rollout
    opt_spec = _build_spec(
        small_mass=small_mass_init,   # start from init spec, optimizer will patch
        large_mass=large_mass_init,
        small_com=small_com_init,
        large_com=large_com_init,
    )
    for param in opt_params.values():
        param.modifier(opt_spec, param)
    opt_model = opt_spec.compile()
    opt_data   = mujoco.MjData(opt_model)
    _, sensor_opt = rollout_lib.rollout(
        opt_model, opt_data, initial_state_packed, ctrl_zeros[:n_steps - 1]
    )
    sensor_opt = np.squeeze(sensor_opt, 0)

    # ------------------------------------------------------------------
    # Phase 6: Plots
    # ------------------------------------------------------------------
    logger.info("\n[Phase 6] Generating comparison plots …")
    for body_name in ("small_cube", "large_cube"):
        plot_comparison(
            model=gt_model,
            times=times,
            sensor_gt=sensor_gt,
            sensor_init=sensor_init,
            sensor_opt=sensor_opt,
            body_name=body_name,
            output_path=output_dir / f"comparison_{body_name}.png",
        )

    residual_path = output_dir / "residual_error.png"
    plot_residual(times, sensor_gt, sensor_init, sensor_opt, residual_path)

    # ------------------------------------------------------------------
    # Phase 7: Save JSON results summary
    # ------------------------------------------------------------------
    logger.info("\n[Phase 7] Saving results summary …")

    true_params_dict = {
        "small_cube_mass": args.small_mass,
        "large_cube_mass": args.large_mass,
        "small_cube_com":  args.small_com,
        "large_cube_com":  args.large_com,
    }
    init_params_dict = {
        "small_cube_mass": small_mass_init,
        "large_cube_mass": large_mass_init,
        "small_cube_com":  small_com_init,
        "large_cube_com":  large_com_init,
    }
    files_dict = {
        "video":                    str(video_path),
        "comparison_small_cube":    str(output_dir / "comparison_small_cube.png"),
        "comparison_large_cube":    str(output_dir / "comparison_large_cube.png"),
        "residual_error":           str(residual_path),
    }

    save_results(
        output_path=output_dir / "results.json",
        true_params=true_params_dict,
        init_params=init_params_dict,
        opt_params=opt_params,
        opt_result=opt_result,
        files=files_dict,
    )

    logger.info("\n✓ All done. Outputs written to: " + str(output_dir))


if __name__ == "__main__":
    main()
