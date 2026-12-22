# SO-101 peg insertion

Imitation learning for peg-in-hole insertion with a simulated SO-101 arm, using
MuJoCo and LeRobot. The project will compare ACT with a diffusion policy on
success rate and failure modes, and test how robust each is to camera and
kinematic calibration errors.

## Status

- [x] Load the arm and move its joints
- [x] Task scene and scripted expert (500/500 random layouts solved)
- [x] Record 100 demonstrations
- [ ] Train and evaluate ACT
- [ ] Write up first results
- [ ] Diffusion policy, domain randomization, calibration-error study
- [ ] Benchmark both policies on a Jetson Orin Nano: speed, precision, success rate

## Layout

```
assets/    robot model
envs/      task scene, environment and robot descriptions
expert/    inverse kinematics, scripted expert and recording
data/      recorded datasets (not in git)
train/     training configurations
eval/      evaluation and failure analysis
scripts/   standalone checks
```

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Watch the simulation

Run from the project folder. On Linux and Windows, use `python` instead of `mjpython`.

```bash
mjpython -m expert.run --episodes 4 --view      # expert solving the task, live
mjpython scripts/move_joints.py --view          # each joint moving in turn
```

To record videos instead:

```bash
python -m expert.run --episodes 4 --video outputs/expert.mp4
python scripts/move_joints.py --video outputs/move_joints.mp4
```

## Test the expert

```bash
python -m expert.run --episodes 500 --first-seed 1000
```

The task is to pick up a 16 mm square peg and insert it into a 25 mm deep hole with 1 mm
clearance on each side. Peg and hole positions and rotations are random. The expert uses
exact object poses from the simulator; learned policies will only see the cameras and
joint positions.

## Record demonstrations

```bash
python -m expert.record --episodes 100
```

This writes a LeRobot dataset to `data/so101_peg_insertion`. Small random disturbances push
the arm off course while the recorded actions stay correct, so the data includes recoveries.
Rendering dominates the run time: about 9 minutes on an M1.

Browse an episode, or watch the disturbed expert live:

```bash
lerobot-dataset-viz --repo-id local/so101_peg_insertion --root data/so101_peg_insertion --episode-index 0
mjpython -m expert.run --episodes 4 --disturbance 0.5 --view
```

## Train

```bash
lerobot-train --config_path=train/act.yaml
```

Uploading models and logs to Hugging Face, LeRobot's default, is turned off.

## Evaluate

```bash
python -m eval.run --policy expert --episodes 100
python -m eval.run --policy outputs/train/act/checkpoints/last/pretrained_model
```

Reports the success rate with its 95% interval, how the failures ended and the time per
decision. Add `--video outputs/eval.mp4` to record it, or use `mjpython` with `--view`.

## Add a robot

Everything specific to the arm is in one `Robot` entry in `envs/robots.py`: model file,
joints, home pose, workspace, and a function that adds the tool frame, finger pads and
wrist camera.

## Robot model

`assets/SO101` is copied unmodified from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
(`Simulation/SO101`, commit `141aea7`, Apache 2.0). Only the files needed for the
follower arm are included. Joint zeros use the "new calibration": the middle of each
joint's range. Finger pads, a grip-force limit and cameras are added in code.
