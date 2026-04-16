#!/usr/bin/env python3
"""
record_video.py — Render a MuJoCo scene.xml offscreen and save 5 seconds as mp4.

Usage:
    python openreal2sim/simulation/mujoco/tools/record_video.py \
        --scene outputs/YCB_0011/simulation/mujoco/scene.xml \
        --output recording.mp4 \
        --duration 5 \
        --fps 60 \
        --width 1280 \
        --height 720
"""

import argparse
import os
from pathlib import Path

# Use software rendering (osmesa) if no display is available.
# This avoids '_gl_context' errors on headless servers.
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import mujoco.renderer
import imageio
import numpy as np


def record(
    scene_xml: Path,
    output: Path,
    duration: float = 5.0,
    fps: int = 60,
    width: int = 1280,
    height: int = 720,
    camera_id: int = -1,  # -1 = free/default camera
) -> None:
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)

    n_frames = int(duration * fps)
    dt = model.opt.timestep
    steps_per_frame = max(1, int(1.0 / (fps * dt)))

    print(f"Recording {n_frames} frames @ {fps} fps, {steps_per_frame} sim steps/frame …")

    frames = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i in range(n_frames):
            # Advance simulation
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)

            renderer.update_scene(data, camera=camera_id)
            frame = renderer.render()          # [H, W, 3] uint8 RGB
            frames.append(frame)

            if i % fps == 0:
                print(f"  {i // fps + 1}/{int(duration)} s")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output), fps=fps, format="mp4", codec="libx264",
                            pixelformat="yuv420p") as writer:
        for frame in frames:
            writer.append_data(frame)

    print(f"Saved {n_frames} frames → {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a MuJoCo scene to mp4")
    parser.add_argument("--scene", type=Path, required=True,
                        help="Path to scene.xml")
    parser.add_argument("--output", type=Path, default=Path("recording.mp4"),
                        help="Output mp4 path (default: recording.mp4)")
    parser.add_argument("--duration", type=float, default=5.0,
                        help="Recording duration in seconds (default: 5)")
    parser.add_argument("--fps", type=int, default=60,
                        help="Frames per second (default: 60)")
    parser.add_argument("--width", type=int, default=1280,
                        help="Frame width in pixels (default: 1280)")
    parser.add_argument("--height", type=int, default=720,
                        help="Frame height in pixels (default: 720)")
    parser.add_argument("--camera", type=int, default=-1,
                        help="Camera id (-1 = free/default, default: -1)")
    args = parser.parse_args()

    record(
        scene_xml=args.scene,
        output=args.output,
        duration=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
        camera_id=args.camera,
    )


if __name__ == "__main__":
    main()
