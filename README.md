# SO-101 peg insertion

![ACT inserting the peg on three unseen layouts](assets/act_insertion.gif)

*ACT trained on 100 demonstrations, on three layouts it has not seen, at twice real speed:
front camera (left) and wrist camera (right). These are successful runs; it solves 60 of 100.
With 400 demonstrations and 200k steps it solves 95.*

Peg-in-hole insertion with a simulated SO-101 arm, learned from demonstrations in MuJoCo
with LeRobot. The goal is to measure how much camera and joint calibration error ACT and a
diffusion policy can tolerate before insertions fail.

The arm picks up a 16 mm square peg and inserts it into a 25 mm deep hole with 1 mm
clearance per side. Peg and hole poses are random. The policies get two camera images and
the joint positions.

## Why this project

I build software for production lines, from assembly and calibration to quality monitoring. I
keep asking myself which assembly steps a robot could take over, and whether it would be
worth it.

Fitting one part into another looks simple, but it needs millimetre accuracy. A robot that
learns from demonstrations could avoid programming every variant by hand. But if it only works
with a perfectly calibrated setup, the effort just moves from programming to calibration and
maintenance.

So this project asks two things: can a policy learn the task from demonstrations, and how
accurate do the cameras and joints have to be for it to keep working?

It is a first step. The plan is to move on to a more complex, hand-like gripper and to tasks
that a simple two-finger gripper cannot do.

## Status

| Policy | Success | Layouts |
|---|---|---|
| Scripted expert (uses true object poses) | 100% | 500 |
| ACT, 100 demonstrations, 100k steps | 60% | 100 |
| ACT, 400 demonstrations, 100k steps | 86% | 100 |
| ACT, 400 demonstrations, 200k steps | 95% | 100 |
| Diffusion policy | not trained yet | |

<img src="assets/plots/training.png" width="640" alt="ACT success on training and unseen layouts over training steps">

Shaded areas are 95% intervals. With 100 demonstrations, ACT levels off after 80k steps. At
100k it solves 85 of the 100 layouts it was trained on but only 60 unseen ones, so it overfits.

With 400 demonstrations and the same number of steps, the gap shrinks from 25 to 5 points. Up
to 200k steps success rises to 95 of 100 unseen layouts (95% interval 89-98%), with most of
the gain by 120k. In all 5 failures the arm reached the hole but missed it.

### Comparing the runs

| | 100 demos, 100k steps | 400 demos, 100k steps | 400 demos, 200k steps |
|---|---|---|---|
| Passes through the data | 33 | 8 | 16 |
| Unseen layouts (95% interval) | 60% (50-69) | 86% (78-91) | 95% (89-98) |
| Training layouts (95% interval) | 85% (77-91) | 91% (84-95) | 99% (95-100) |
| Never touched the peg | 5 | 0 | 0 |
| Did not lift the peg | 14 | 4 | 0 |
| Missed the hole | 21 | 10 | 5 |

The failures are counted on the 100 unseen layouts. All runs use the same ones, so they can be
compared layout by layout. The p-values are from an exact McNemar test.

| Change | Newly solved | Newly failed | p |
|---|---|---|---|
| 100 to 400 demonstrations, both 100k steps | 31 | 5 | < 0.001 |
| 100k to 200k steps, both 400 demonstrations | 11 | 2 | 0.02 |

- More demonstrations gave the larger gain, although each one was seen only a quarter as often.
  Variety helped more than repetition.
- Doubling the steps removed the remaining grasp failures and halved the missed holes. What is
  left is the last part of the task, where only 1 mm of clearance is available.
- With calibration errors, the longer training gained most in the middle range: 58 to 86% with
  the front camera shifted by 5 mm, 27 to 47% with joint offsets of 2°. For the largest front
  camera rotation, front focal length and joint offset there is no clear gain.

The test only covers the choice of layouts. Each setting was trained once, so differences
caused by the training itself are not measured.

### Calibration errors

Success on the same 100 layouts, with errors the policy was not trained for. With 100
layouts the 95% interval is up to 10 points either way, so small differences mean little.

<img src="assets/plots/calibration.png" width="560" alt="Success against the size of each calibration error">

| Error | Size | 100 demos, 100k steps | 400 demos, 100k steps | 400 demos, 200k steps |
|---|---|---|---|---|
| None | | 60% | 86% | 95% |
| Front camera rotated | 0.5° / 1° / 2° / 4° | 44 / 28 / 12 / 4% | 65 / 38 / 21 / 11% | 83 / 58 / 29 / 16% |
| Front camera shifted | 2 / 5 / 10 / 20 mm | 60 / 46 / 21 / 7% | 86 / 58 / 39 / 11% | 96 / 86 / 48 / 19% |
| Front focal length | 1 / 2 / 5 / 10% | 59 / 55 / 40 / 23% | 90 / 80 / 61 / 35% | 98 / 96 / 81 / 30% |
| Wrist camera rotated | 0.5° / 1° / 2° / 4° | 55 / 57 / 55 / 53% | 89 / 85 / 88 / 85% | 96 / 96 / 96 / 95% |
| Wrist camera shifted | 2 / 5 / 10 / 20 mm | 58 / 55 / 52 / 42% | 86 / 79 / 78 / 55% | 95 / 94 / 88 / 77% |
| Wrist focal length | 1 / 2 / 5 / 10% | 56 / 53 / 52 / 52% | 86 / 83 / 87 / 81% | 95 / 96 / 94 / 95% |
| Joint offsets (RMS) | 0.5° / 1° / 2° / 4° | 54 / 42 / 21 / 5% | 77 / 69 / 27 / 8% | 95 / 83 / 47 / 10% |

The front camera pose matters most. A 2 mm shift has no measurable effect in any run. A
5 mm shift costs 28 points after 100k steps with 400 demonstrations and 9 after 200k. But one
degree of rotation still costs 37 points, while the wrist camera can be rotated by four degrees
without loss.

The scripted expert plans with the nominal kinematics and has no cameras to correct itself.
With the same joint offsets it reaches 100 / 85 / 28 / 6%. At 2° the policy trained for 200k
steps does better, 47% against 28% on the same layouts (p = 0.003). This suggests that it uses the images
to correct part of the error. At the other sizes there is no clear difference.

### Which camera it uses

The same 100 layouts with one camera replaced by its average training colour:

| Hidden camera | 100 demos, 100k steps | 400 demos, 100k steps | 400 demos, 200k steps |
|---|---|---|---|
| None | 60% | 86% | 95% |
| Wrist | 36% | 9% | 30% |
| Front | 0% | 2% | 2% |

A black image gives nearly the same (wrist 34 / 11 / 29%, front 0 / 2 / 2%). The policies
trained on 400 demonstrations need both cameras, although they tolerate errors in the wrist
camera's pose.

All results are from simulation, with one training run per dataset.

Next: diffusion policy, domain randomization, inference benchmark on a Jetson Orin Nano.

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

Record the same demonstrations with both cameras displaced at random in each episode, here by
up to 10 mm and 2°:

```bash
python -m expert.record --episodes 100 --camera-shift 10 --camera-rotation 2 --root data/varied_cameras
```

Train ACT. A short run first, then the full 100k steps (about 18 h on an M1):

```bash
lerobot-train --config_path=train/act.yaml --steps=300 --output_dir=outputs/train/test
lerobot-train --config_path=train/act.yaml
```

Train the diffusion policy. The model is half the default width, to fit into 8 GB of GPU memory:

```bash
lerobot-train --config_path=train/diffusion.yaml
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
| `--training-layouts` | test on the recorded layouts, to measure overfitting |
| `--view` | live view (with `mjpython` on macOS) |
| `--video outputs/eval.mp4` | save front and wrist views |
| `--policy expert` | run the scripted expert as a reference |

Results are written to `outputs/eval/`.

Hide a camera from the policy:

```bash
python -m eval.run --policy outputs/train/act/checkpoints/last/pretrained_model --hide-camera wrist
```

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

Redraw the plots from the saved results. This needs every checkpoint of both ACT runs
evaluated on 100 layouts, with and without `--training-layouts`, and all calibration errors:

```bash
python -m eval.plots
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
