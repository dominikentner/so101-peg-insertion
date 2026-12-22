"""Day 1: load the SO-101 in MuJoCo and move each joint in turn.

    python scripts/move_joints.py                      # headless check
    python scripts/move_joints.py --video out.mp4      # also record a video
    mjpython scripts/move_joints.py --view             # live viewer (macOS)
    python scripts/move_joints.py --view               # live viewer (Linux/Windows)

Each joint follows a smooth out-and-back excursion from the home pose while the
others hold. The script reports commanded vs. reached motion and exits non-zero
if a joint does not track its command.
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "third_party" / "SO101" / "scene.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Arm raised and folded, clear of the floor (rad).
HOME = np.array([0.0, -0.6, 0.6, 0.6, 0.0, 0.0])
# Peak excursion from HOME for each joint (rad).
EXCURSION = np.array([0.8, 0.5, -0.6, 0.6, 1.2, 1.2])

SETTLE_S = 1.0  # hold HOME before moving
MOVE_S = 2.0  # duration of one out-and-back excursion
FPS = 30
MAX_ERROR_RAD = np.deg2rad(3.0)


def command(t: float) -> np.ndarray:
    """Joint position targets at time t."""
    target = HOME.copy()
    index = int((t - SETTLE_S) // MOVE_S)
    if t >= SETTLE_S and index < len(JOINTS):
        phase = ((t - SETTLE_S) % MOVE_S) / MOVE_S
        target[index] += EXCURSION[index] * 0.5 * (1 - np.cos(2 * np.pi * phase))
    return target


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--view", action="store_true", help="open the live viewer")
    parser.add_argument("--video", type=Path, help="write an mp4 to this path")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    qpos_ids = np.array([model.joint(name).qposadr[0] for name in JOINTS])
    act_ids = np.array([model.actuator(name).id for name in JOINTS])
    low, high = model.actuator_ctrlrange[act_ids].T
    for pose in (HOME, HOME + EXCURSION):
        if np.any(pose < low) or np.any(pose > high):
            raise ValueError(f"target outside the actuator range: {pose}")

    data.qpos[qpos_ids] = HOME
    data.ctrl[act_ids] = HOME
    mujoco.mj_forward(model, data)

    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.15, 0.0, 0.15]
    camera.distance, camera.azimuth, camera.elevation = 0.9, 130, -20

    viewer = renderer = None
    frames = []
    if args.view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = camera.lookat
        viewer.cam.distance = camera.distance
        viewer.cam.azimuth, viewer.cam.elevation = camera.azimuth, camera.elevation
    if args.video:
        renderer = mujoco.Renderer(model, height=480, width=640)

    commanded, reached, contacts = [], [], set()
    n_steps = round((SETTLE_S + MOVE_S * len(JOINTS)) / model.opt.timestep)
    frame_steps = round(1 / FPS / model.opt.timestep)
    start = time.perf_counter()

    for step in range(n_steps):
        target = command(data.time)
        data.ctrl[act_ids] = target
        mujoco.mj_step(model, data)
        commanded.append(target)
        reached.append(data.qpos[qpos_ids].copy())
        for g1, g2 in data.contact.geom:
            contacts.add(tuple(sorted(model.body(model.geom_bodyid[g]).name for g in (g1, g2))))

        if step % frame_steps == 0:
            if renderer:
                renderer.update_scene(data, camera)
                frames.append(renderer.render())
            if viewer:
                if not viewer.is_running():
                    print("Viewer closed early; skipping the report.")
                    return 0
                viewer.sync()
                time.sleep(max(0.0, data.time - (time.perf_counter() - start)))

    if viewer:
        viewer.close()
    if renderer:
        write_video(args.video, frames)
        renderer.close()
        print(f"Wrote {args.video}")

    commanded, reached = np.array(commanded), np.array(reached)
    error = np.abs(commanded - reached).max(axis=0)
    print(f"{'joint':<15}{'commanded':>11}{'reached':>10}{'max error':>11}   (deg)")
    for i, name in enumerate(JOINTS):
        print(
            f"{name:<15}{np.rad2deg(np.ptp(commanded[:, i])):>11.1f}"
            f"{np.rad2deg(np.ptp(reached[:, i])):>10.1f}{np.rad2deg(error[i]):>11.2f}"
        )
    print("Contacts:", ", ".join(f"{a}-{b}" for a, b in sorted(contacts)) or "none")

    ok = bool(np.all(error < MAX_ERROR_RAD))
    print("PASS" if ok else f"FAIL: error above {np.rad2deg(MAX_ERROR_RAD):.0f} deg")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
