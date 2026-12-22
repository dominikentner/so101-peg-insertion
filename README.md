# SO-101 peg insertion

Imitation learning for peg-in-hole insertion with a simulated SO-101 arm, using
MuJoCo and LeRobot. The project will compare ACT with a diffusion policy on
success rate and failure modes, and test how robust each is to camera and
kinematic calibration errors.

## Status

- [x] Load the arm and move its joints
- [ ] Task scene and scripted expert
- [ ] Record 50–100 demonstrations
- [ ] Train and evaluate ACT
- [ ] Write up first results
- [ ] Diffusion policy, domain randomization, calibration-error study
- [ ] Deploy and benchmark on NVIDIA Jetson / AGX Xavier

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Move the joints

```bash
python scripts/move_joints.py                               # headless check
python scripts/move_joints.py --video outputs/day1_joints.mp4
mjpython scripts/move_joints.py --view                      # live viewer on macOS
```

On Linux and Windows, use `python` instead of `mjpython` for the viewer.

The script moves each joint in turn and fails if any joint is ever more than 3°
from its command.

## Robot model

`third_party/SO101` is copied unmodified from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
(`Simulation/SO101`, commit `141aea7`, Apache 2.0). Only the files needed for the
follower arm are included. Joint zeros use the "new calibration": the middle of
each joint's range.
