# SO-101 peg insertion

![ACT inserting the peg on three unseen layouts](assets/act_insertion.gif)

*ACT trained on 100 demonstrations, on three layouts it has not seen, at twice real speed:
front camera (left) and wrist camera (right). These are successful runs; it solves 60 of 100.
With 400 demonstrations it solves more than 90.*

Peg-in-hole insertion with a simulated SO-101 arm, learned from demonstrations in MuJoCo
with LeRobot. It measures how much camera and joint calibration error ACT and a diffusion
policy tolerate before insertions fail.

**[Read the report](REPORT.md)** for the method, all results and the discussion.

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

## Results

Success in percent on 100 layouts that were not used for training. Each policy was trained twice on
the same 400 demonstrations for 200k steps, shown as run 1 / run 2:

| | ACT, fixed cameras | ACT, varied cameras | Diffusion, fixed cameras |
|---|---|---|---|
| No error | 95 / 91 | 81 / 83 | 96 / 96 |
| Front camera turned by 1° | 58 / 51 | 75 / 79 | 48 / 25 |
| Front camera turned by 2° | 29 / 20 | 75 / 90 | 12 / 3 |
| Wrist camera moved by 5 mm | 94 / 91 | 79 / 80 | 28 / 74 |
| Joint offsets of 1° | 83 / 84 | 69 / 62 | 74 / 80 |

*Varied cameras* means that both cameras were moved a little in every demonstration.

<img src="assets/plots/tolerance.png" width="760" alt="Success of the three policies against the size of six calibration errors">

Dots are the two runs, lines their mean, and shaded areas the range between them.

- **A good success rate is not enough.** Both diffusion runs solve 96% without an error, but they
  fail on different errors. A policy should be tested with a slightly wrong setup before it is used.
- **The front camera angle matters most for ACT.** One degree costs about 40 points.
- **Varying the cameras in training helps**, but costs about 10 points when nothing is wrong. It does
  not help against joint offsets.

### On a Jetson Orin Nano

The policies also run on a small robot computer, converted to ONNX and TensorRT. The robot stays
simulated on the main computer and keeps moving while the Jetson decides. Even its smallest power mode
(7 W) is fast enough.

| | Computing time per decision (full power / 7 W mode) | Success on the Jetson | On the M1 |
|---|---|---|---|
| ACT, FP16 | 15 / 22 ms | 96% | 95% |
| Diffusion, FP16 | 86 / 113 ms | 95% | 96% |

<img src="assets/jetson/window.png" width="620" alt="Window on the Jetson with both camera images and the planned joint angles">

*What the Jetson sees and plans, during a decision of the diffusion policy.*

The robot is simulated in all tests. The next step is the same calibration test on a real arm.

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

Values in the config can be overridden. This records 400 demonstrations and trains the second
fixed-camera run of the report:

```bash
python -m expert.record --episodes 400 --root data/so101_peg_insertion_400
lerobot-train --config_path=train/act.yaml --dataset.root=data/so101_peg_insertion_400 \
  --dataset.video_backend=pyav --steps=400000 --save_freq=100000 --seed=2000 \
  --output_dir=outputs/train/act_400_seed2
```

Train the diffusion policy. The model is half the default width, to fit into 8 GB of GPU memory:

```bash
lerobot-train --config_path=train/diffusion.yaml
```

Most runs in the report were trained on a rented RTX 4090 (Vast.ai, Ubuntu 24.04, Python 3.12,
PyTorch 2.15.0 with CUDA 13.2). 200k steps took 1 h 40 min for ACT and 2 h 7 min for diffusion, at
$0.44 per hour.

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
| `--n-action-steps 32` | replan after 32 actions instead of 100 |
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
cases.

### Run a policy on a Jetson

Tested on a Jetson Orin Nano Super with JetPack 6.2 and TensorRT 10.3. Convert the policy on the main
computer, then copy the code and the model to the Jetson:

```bash
pip install -r jetson/requirements.txt
python -m jetson.export --policy outputs/train/act/checkpoints/last/pretrained_model --name act
ssh USER@JETSON mkdir -p so101/models
scp -r jetson USER@JETSON:so101/
scp -r outputs/jetson/models/act USER@JETSON:so101/models/
```

On the Jetson, in the folder `so101`, build the TensorRT versions, check their precision, speed and
power, and start the server:

```bash
bash jetson/build.sh models/act
python3 -m jetson.check models/act
python3 -m jetson.server
```

Open a tunnel from the main computer in a second terminal, then evaluate as usual. The policy is
given as `jetson:MODEL:PRECISION:DELAY`. The delay is the time allowed per decision, in control steps
of 33 ms. For diffusion, `:5` at the end uses 5 denoising steps instead of 10.

```bash
ssh -N -L 5600:127.0.0.1:5600 USER@JETSON
python -m eval.run --policy jetson:act:fp16:1 --episodes 100
```

`python3 -m jetson.window` shows the images and planned movements on the Jetson's own screen.

### Tests and plots

The tests check the calibration errors against the geometry they should produce, and that no action
is used too early or too late when a policy runs with a delay:

```bash
python -m unittest discover tests
```

Redraw the plots from the saved results. This needs the evaluated checkpoints and all calibration
errors of every run in the report:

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
