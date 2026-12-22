# SO-101 peg insertion

Peg-in-hole insertion with a simulated SO-101 arm, learned from demonstrations in MuJoCo
with LeRobot. The goal is to measure how much camera and joint calibration error ACT and a
diffusion policy can tolerate before insertions fail.

The arm picks up a 16 mm square peg and inserts it into a 25 mm deep hole with 1 mm
clearance per side. Peg and hole poses are random. The policies get two camera images and
the joint positions.

## Status

| Policy | Success | Layouts |
|---|---|---|
| Scripted expert (uses true object poses) | 100% | 500 |
| ACT | not trained yet | |
| Diffusion policy | not trained yet | |

Scripted expert with joint offsets, 100 layouts each. It plans with the nominal kinematics
and has no cameras to correct itself, so it serves as the baseline without visual feedback:

| Joint offset (RMS) | 0.5° | 1° | 2° | 4° |
|---|---|---|---|---|
| Success | 100% | 85% | 28% | 6% |

Next: train ACT, calibration error study, diffusion policy, domain randomization, inference
benchmark on a Jetson Orin Nano.

## Setup

Python 3.12. Developed on macOS (M1).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run everything from the project folder. `mjpython` is only needed for live views on macOS;
use `python` elsewhere.

Watch the expert, or test it on 500 layouts:

```bash
mjpython -m expert.run --episodes 4 --view
python -m expert.run --episodes 500 --first-seed 1000
```

Record demonstrations (about 12 min on an M1) and browse them:

```bash
python -m expert.record --episodes 100
lerobot-dataset-viz --repo-id local/so101_peg_insertion --root data/so101_peg_insertion --episode-index 0
```

Train ACT. A short run first, then the full 100k steps (about 18 h on an M1):

```bash
lerobot-train --config_path=train/act.yaml --steps=300 --output_dir=outputs/train/test
lerobot-train --config_path=train/act.yaml
```

Resume an interrupted run:

```bash
lerobot-train --config_path=outputs/train/act/checkpoints/last/pretrained_model/train_config.json --resume=true
```

Evaluate a checkpoint on layouts not used for training:

```bash
python -m eval.run --policy outputs/train/act/checkpoints/last/pretrained_model --episodes 100
```

| Option | Effect |
|---|---|
| `--n-action-steps 25` | replan after 25 actions instead of 100 |
| `--view` | live view (with `mjpython` on macOS) |
| `--video outputs/eval.mp4` | save front and wrist views |
| `--policy expert` | run the scripted expert as a reference |

Results are written to `outputs/eval/`.

Measure how success drops as one calibration error grows:

```bash
python -m eval.calibration --policy expert --error joint_offset --sizes 0 0.5 1 2 4 --episodes 100
```

| Error | Meaning | Unit |
|---|---|---|
| `front_shift`, `wrist_shift` | camera displaced | mm |
| `front_rotation`, `wrist_rotation` | camera turned | deg |
| `front_focal`, `wrist_focal` | wrong focal length | % |
| `joint_offset` | encoder zero error, RMS over the arm joints | deg |

Directions are random but fixed per layout, so sizes and policies are compared on the same
cases. The tests check each error against the geometry it should produce:

```bash
python -m unittest discover tests
```

## Notes

- Demonstrations include small joint disturbances (0.5° std). The recorded action is the
  undisturbed one, so the data contains corrections.
- Training layouts use seeds from 10000, evaluation uses lower ones.
- Grip force is limited to about 8 N. At full motor torque the 20 g peg sank into the soft
  contacts and slipped while being carried.
- The hole and finger pads are built from boxes, because MuJoCo collides meshes as convex
  hulls.
- Arm-specific settings are in `envs/robots.py`.

## Credits

Robot model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
(commit `141aea7`, Apache 2.0), unmodified in `assets/SO101`.
