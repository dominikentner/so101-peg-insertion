# How much calibration error can a learned peg insertion policy tolerate?

Dominik Entner, December 2026

## Abstract

Learned policies can insert a peg reliably in simulation, but how accurate does the setup have to
be? A simulated SO-101 arm learned the task from 400 demonstrations with ACT and with a diffusion
policy, two training runs each, and was then tested with seven kinds of calibration error. Without
errors, both solve more than 90% of unseen layouts, but a front camera turned by only 1° takes ACT
to 58 and 51% and diffusion to 48 and 25%. Varying the camera poses in training keeps ACT at 75 and
79%, but costs about 10 points when nothing is wrong. Two runs with the same success rate can
tolerate very different errors, so a policy should be tested with a slightly wrong setup before it
is used. On a Jetson Orin Nano in half precision, both policies keep their success rate while the
arm moves during each decision. The robot is simulated in all tests.

## 1 Introduction

Inserting one part into another needs millimetre accuracy. A robot that learns the task from
demonstrations could avoid programming every variant by hand. But a learned policy depends on the
setup it was trained with. In use, a camera gets bumped, a mount loosens or a joint is re-zeroed
slightly wrong. If the policy then fails, the effort has only moved from programming to calibration
and maintenance.

This report asks three questions:

1. How accurate do the cameras and joints have to be for a learned insertion policy to work?
2. Do two common policy types, ACT and diffusion policy, tolerate the same errors?
3. Does varying the camera poses in training make a policy more tolerant, and at what price?

## 2 Related work

**ACT** [1] predicts a chunk of future actions from the current images and joint positions. Fewer
decisions per episode mean fewer chances for small mistakes to add up. **Diffusion policy** [2] also
predicts a sequence of actions, but starts from random noise and refines it step by step. **DART**
[3] adds noise to the demonstrator's actions while recording, so that the data shows how to recover
from small errors. **Domain randomization** [4] varies the simulation during training, so that a
policy does not rely on details that will differ later. This report applies that idea to camera
poses only.

## 3 Method

### 3.1 Task

A simulated SO-101 arm with five joints and a gripper picks up a 16 mm square peg and inserts it
into a 25 mm deep hole with 1 mm of clearance on each side. The simulator is MuJoCo, with a control
rate of 30 Hz. Peg and hole are placed at random in every episode. The policy sees a front camera, a
wrist camera (240 x 320 pixels each) and the joint positions. It never sees the true position of the
peg or the hole.

An attempt succeeds if the peg stands upright in the hole, reaches the bottom and has been released,
and stays so for half a second. The time limit is 12 s.

### 3.2 Demonstrations

A scripted expert solves the task with inverse kinematics and the true object positions. It solved
500 of 500 test layouts. 400 of its episodes (98,400 frames) are the training data. Following the
idea of DART, the arm is pushed off its path by smooth joint noise (0.5° standard deviation, reduced
near contact) while the undisturbed command is recorded.

There are two versions of the data with the same layouts and motions:

- **Fixed cameras:** both cameras are always in their nominal pose.
- **Varied cameras:** in each episode, both cameras are displaced in a random direction by up to
  10 mm and turned by up to 2°.

### 3.3 Policies

| | ACT | Diffusion policy |
|---|---|---|
| Parameters | about 52 million | about 89 million |
| Observations per decision | 1 | 2 |
| Actions used per decision | 100 (3.3 s) | 32 (1.1 s) |
| Batch size | 8 | 8 |
| Training steps | 200,000 or 400,000 | 200,000 |

Both use LeRobot 0.7.1. The diffusion model has half the default width and uses 10 DDIM [5] steps
per decision. The settings are in `train/act.yaml` and `train/diffusion.yaml`; only the data folder,
the number of steps and the seed were changed.

Each setting is trained twice, with seeds 1000 and 2000, on the same demonstrations. The tables call
them run 1 and run 2. The first fixed-camera ACT run stopped at 200,000 steps, so ACT with fixed
cameras has only one run at 400,000. The first varied-camera run was continued from its checkpoint
at 200,000 steps.

All runs except the first fixed-camera one were trained on one rented RTX 4090 (Vast.ai, 24 CPU
threads, Ubuntu 24.04, PyTorch 2.15.0 with CUDA 13.2) at $0.44 per hour. 200,000 steps took 1 h 40
min for ACT and 2 h 7 min for diffusion, so about $0.73 and $0.93. The first fixed-camera run used
other hardware with the same training settings.

### 3.4 Evaluation

Every policy is tested on the same 100 layouts, none of which are in the training data. One error at
a time is added to the simulated setup: a shifted or turned camera, a wrong focal length, or an
offset in the joint encoders. The direction is random but fixed for each layout, so all policies and
error sizes face the same cases.

Policies are always compared at 200,000 and 400,000 steps, not at their best checkpoint. Intervals
are 95% Wilson intervals. Two policies are compared layout by layout with an exact McNemar test. The
p-values are not corrected for the number of comparisons, so a single value near 0.05 means little.

## 4 Results

### 4.1 Without calibration errors

| Policy | Run | Unseen layouts (95% interval) | Training layouts (95% interval) |
| --- | --- | --- | --- |
| ACT, fixed, 200k | 1 | 95% (89-98) | 99% (95-100) |
| ACT, fixed, 200k | 2 | 91% (84-95) | 99% (95-100) |
| ACT, fixed, 400k | 2 | 94% (88-97) | 100% (96-100) |
| ACT, varied, 200k | 1 | 81% (72-87) | 85% (77-91) |
| ACT, varied, 200k | 2 | 83% (74-89) | 92% (85-96) |
| ACT, varied, 400k | 1 | 85% (77-91) | 92% (85-96) |
| ACT, varied, 400k | 2 | 83% (74-89) | 89% (81-94) |
| Diffusion, fixed, 200k | 1 | 96% (90-98) | 97% (92-99) |
| Diffusion, fixed, 200k | 2 | 96% (90-98) | 93% (86-97) |

Between ACT with fixed cameras and the diffusion policy, no difference can be shown here (p = 1.00
for the first runs, p = 0.18 for the second). Varying the cameras in training costs accuracy: after
400,000 steps, ACT solves 94% with fixed cameras, but 85 and 83% with varied ones (p = 0.035 and p =
0.013). Doubling the training steps changes little in either case.

![Success on unseen layouts over the training steps](assets/plots/learning.png)

*Figure 1: Success on unseen layouts during training. Run 1 was tested every 20,000 steps, run 2
every 100,000.*

Figure 1 shows that ACT reaches most of its final success within about 120,000 steps. Diffusion
needs longer, and how fast it learns depends on the run: after 100,000 steps, one run solves 65% of
the layouts and the other 11%, but both end at 96%. Single checkpoints of the varied-camera policy
also move up and down by 10 points or more, so a difference of that size between two checkpoints
means little. The cost of varied cameras is of similar size, but it appears in both runs and at both
training lengths.

### 4.2 With calibration errors

![Success against the size of six calibration errors](assets/plots/tolerance.png)

*Figure 2: Success against the size of the error after 200,000 steps. Dots are the two runs, lines
their mean, and shaded areas the range between them. The wrist focal length is only in the table.*

Success in percent on the same 100 layouts, as run 1 / run 2. A dash means there is no such run:

| Error | Size | ACT, fixed, 200k | ACT, fixed, 400k | ACT, varied, 200k | ACT, varied, 400k | Diffusion, fixed, 200k |
| --- | --- | --- | --- | --- | --- | --- |
| None |  | 95 / 91 | – / 94 | 81 / 83 | 85 / 83 | 96 / 96 |
| Front camera turned | 0.5° | 83 / 87 | – / 84 | 78 / 83 | 89 / 85 | 82 / 59 |
|  | 1° | 58 / 51 | – / 55 | 75 / 79 | 85 / 79 | 48 / 25 |
|  | 2° | 29 / 20 | – / 25 | 75 / 90 | 85 / 79 | 12 / 3 |
|  | 4° | 16 / 24 | – / 18 | 55 / 61 | 65 / 62 | 7 / 0 |
| Front camera moved | 2 mm | 96 / 94 | – / 95 | 86 / 87 | 91 / 83 | 97 / 85 |
|  | 5 mm | 86 / 86 | – / 85 | 86 / 90 | 91 / 86 | 76 / 69 |
|  | 10 mm | 48 / 52 | – / 50 | 85 / 89 | 91 / 88 | 39 / 29 |
|  | 20 mm | 19 / 23 | – / 22 | 72 / 80 | 84 / 71 | 7 / 3 |
| Front focal length | 1% | 98 / 96 | – / 97 | 84 / 83 | 89 / 81 | 96 / 93 |
|  | 2% | 96 / 95 | – / 95 | 85 / 83 | 92 / 84 | 89 / 77 |
|  | 5% | 81 / 77 | – / 83 | 85 / 84 | 92 / 80 | 40 / 6 |
|  | 10% | 30 / 29 | – / 40 | 82 / 83 | 86 / 80 | 35 / 1 |
| Wrist camera turned | 0.5° | 96 / 92 | – / 95 | 80 / 82 | 85 / 83 | 97 / 94 |
|  | 1° | 96 / 91 | – / 95 | 82 / 84 | 85 / 83 | 95 / 89 |
|  | 2° | 96 / 90 | – / 95 | 79 / 85 | 85 / 83 | 79 / 82 |
|  | 4° | 95 / 91 | – / 94 | 80 / 85 | 87 / 82 | 44 / 65 |
| Wrist camera moved | 2 mm | 95 / 94 | – / 95 | 80 / 83 | 84 / 84 | 94 / 97 |
|  | 5 mm | 94 / 91 | – / 94 | 79 / 80 | 81 / 84 | 28 / 74 |
|  | 10 mm | 88 / 83 | – / 94 | 77 / 79 | 81 / 85 | 15 / 56 |
|  | 20 mm | 77 / 77 | – / 84 | 74 / 75 | 77 / 76 | 2 / 43 |
| Wrist focal length | 1% | 95 / 93 | – / 95 | 82 / 83 | 86 / 82 | 99 / 95 |
|  | 2% | 96 / 93 | – / 95 | 81 / 86 | 84 / 84 | 95 / 93 |
|  | 5% | 94 / 93 | – / 95 | 79 / 79 | 84 / 82 | 93 / 96 |
|  | 10% | 95 / 92 | – / 93 | 77 / 82 | 85 / 83 | 63 / 81 |
| Joint offset (RMS) | 0.5° | 95 / 93 | – / 93 | 77 / 78 | 83 / 78 | 91 / 87 |
|  | 1° | 83 / 84 | – / 83 | 69 / 62 | 73 / 65 | 74 / 80 |
|  | 2° | 47 / 49 | – / 54 | 38 / 38 | 45 / 41 | 39 / 38 |
|  | 4° | 10 / 9 | – / 11 | 7 / 9 | 8 / 9 | 5 / 10 |

Figure 2 and the table show five things.

**Turning the front camera hurts both policies trained with fixed cameras.** One degree takes ACT
from 95 to 58% in the first run and from 91 to 51% in the second. Diffusion drops from 96 to 48% and
from 96 to 25%. Training ACT for longer does not help: after 400,000 steps it is at 55%. At 2°,
diffusion is below ACT in both runs (12 and 3%, against 29 and 20%).

**Diffusion depends more on the wrist camera than ACT.** Moving it by 5 mm leaves ACT at 94 and 91%,
but takes diffusion to 28 and 74%. The direction is the same in both runs (p < 0.001 and p = 0.002),
but the size of the effect is not.

**Equal success without errors does not mean equal tolerance.** Both diffusion runs solve 96% of the
layouts without an error. With the front camera turned by 1° they reach 48 and 25%, and with the
wrist camera moved by 5 mm 28 and 74% (both p < 0.001). The first run copes better with front camera
errors, the second with wrist camera errors. The two runs differ only in the training seed.

**Varied cameras in training make ACT tolerant to front camera errors.** After 400,000 steps and
with the camera turned by 2°, the two varied-camera runs reach 85 and 79%, against 25% with fixed
cameras (both p < 0.001). With the camera moved by 10 mm they reach 91 and 88%, against 50%. The
advantage remains beyond the range used in training (4° and 20 mm), and for a wrong focal length of
10%, which was never varied. Its size differs between the runs: at 20 mm they reach 84 and 71%.

**Joint offsets are not helped by varied cameras.** At 1° and after 400,000 steps, the varied-camera
runs reach 73 and 65%, against 83% with fixed cameras. They are also behind without any error, so
this does not show that they are more sensitive to joint offsets. At 2° every policy fails on about
half of the layouts or more. The scripted expert, which cannot see its own error, reaches 28% there.

### 4.3 Which camera the policies use

Success in percent with one camera image replaced by its average colour, as run 1 / run 2:

| Hidden camera | ACT, fixed, 200k | ACT, fixed, 400k | ACT, varied, 200k | ACT, varied, 400k | Diffusion, fixed, 200k |
| --- | --- | --- | --- | --- | --- |
| Wrist | 30 / 4 | – / 13 | 31 / 23 | 51 / 23 | 0 / 9 |
| Front | 2 / 1 | – / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

No policy works without the front camera. Without the wrist camera, the result depends strongly on
the training run: two runs with the same settings and data can differ by more than 25 points. These
numbers therefore do not show which way of training relies less on the wrist camera.

### 4.4 How often a policy looks

ACT normally uses new images every 3.3 s and diffusion every 1.1 s. To see whether this explains the
difference with a moved wrist camera, the same trained policies were run at another rate
(`--n-action-steps`). 2.1 s is the longest this diffusion policy can plan ahead. Success in percent,
as run 1 / run 2:

| Policy | New images every | No error | Wrist camera moved 5 mm | Moved 10 mm |
|---|---|---|---|---|
| ACT, fixed, 200k | 3.3 s (normal) | 95 / 91 | 94 / 91 | 88 / 83 |
| ACT, fixed, 200k | 1.1 s | 93 / 91 | 82 / 73 | 69 / 50 |
| Diffusion, fixed, 200k | 1.1 s (normal) | 96 / 96 | 28 / 74 | 15 / 56 |
| Diffusion, fixed, 200k | 2.1 s | 96 / 93 | 34 / 33 | not tested |

Without an error, the rate makes no clear difference. With a moved wrist camera, ACT gets worse when
it looks more often, in both runs (p = 0.004 and p < 0.001 at 5 mm). Diffusion does not get better
when it looks less often: the first run stays about the same (p = 0.39) and the second gets much
worse (p < 0.001). How often a policy looks therefore matters, but it does not explain diffusion's
sensitivity.

### 4.5 Speed

Average of both runs without calibration errors:

|  | ACT, fixed, 200k | ACT, varied, 200k | Diffusion, fixed, 200k |
| --- | --- | --- | --- |
| Time per successful insertion | 7.6 s | 7.6 s | 8.3 s |
| Computing time per decision | 0.06 s | 0.07 s | 0.47 s |
| Decisions per insertion | 3 | 3 | 8 |
| Time per good part | 8.5 s | 10.3 s | 8.8 s |
| Time per good part if the arm waits for each decision | 8.7 s | 10.5 s | 12.8 s |

An attempt takes about as long with varied cameras as with fixed ones, but more attempts fail, so
each good part takes longer. This assumes that a failed attempt costs the full 12 s and can then be
repeated. If a failure damages the part or stops the line, the difference is larger.

The simulation pauses while the policy computes, so only the last row includes computing time. It
was measured on an Apple M1 with up to three tests running at once and is approximate. A robot that
computes the next actions while it moves would lose less time (section 4.6). All policies copy the
pace of the scripted expert, which needs 7.4 s; faster demonstrations were not tested.

### 4.6 On a Jetson Orin Nano

A robot would carry a small computer, so the first run of ACT and of diffusion (fixed cameras,
200,000 steps) was also tested on a Jetson Orin Nano Super with 8 GB. The robot stays simulated on
the main computer, and the Jetson makes the decisions (Figure 3).

![The computer simulates the robot, the Jetson decides](assets/jetson/loop.png)

*Figure 3: The simulation sends camera images and joint positions to the Jetson and gets joint
targets back.*

The policies were converted to ONNX and then to TensorRT 10.3, in full (FP32) and half precision
(FP16). On 30 recorded moments, the ONNX version differs from the original by less than 0.001°.
TensorRT in FP16 differs by 0.02° on average for the arm joints and by at most 0.4°. The gripper
differs by up to 3°, at a moment when it is opening or closing quickly.

**Speed.** Computing time per decision at the pace the robot needs, so every 3.3 s for ACT and every
1.1 s for diffusion. It includes preparing the images, but not the network between the two
computers. MAXN_SUPER is the fastest power mode of the Jetson, 7 W the most economical one, with
half of the GPU switched off:

| Policy | Precision | MAXN_SUPER | 7 W |
|---|---|---|---|
| ACT | FP16 | 15 ms | 22 ms |
| ACT | FP32 | 29 ms | 46 ms |
| Diffusion | FP16 | 86 ms | 113 ms |
| Diffusion | FP32 | 108 ms | 177 ms |

At this pace the whole board needs about 5 W on average in both modes (4.5 to 5.7 W between
measurements), hardly more than when idle, so the 7 W mode saves little energy here. Without breaks,
a decision is faster, probably because the clock stays high (at full power 12 ms for ACT and 40 ms
for diffusion in FP16), but the board then needs up to 17 W.

**Success.** In the tests above, the simulation waited for each decision. Here the arm keeps moving:
the images are taken 33 ms (ACT) or 133 ms (diffusion) before the new actions are needed, and the
actions for that time are skipped. This covers the longest FP16 decision measured in both power
modes. The same 100 layouts, without calibration errors:

| Policy | Computed on | Time allowed per decision | Success (95% interval) |
|---|---|---|---|
| ACT | Apple M1 | the arm waits | 95% (89-98) |
| ACT | Jetson, FP16 | 33 ms | 96% (90-98) |
| ACT | Jetson, FP32 | 33 ms | 96% (90-98) |
| Diffusion | Apple M1 | the arm waits | 96% (90-98) |
| Diffusion | Jetson, FP16 | 133 ms | 95% (89-98) |
| Diffusion | Jetson, FP32 | 133 ms | 95% (89-98) |
| Diffusion | Jetson, FP32 | 200 ms | 99% (95-100) |
| Diffusion, 5 instead of 10 denoising steps | Jetson, FP16 | 133 ms | 97% (92-99) |

No difference to the results on the M1 can be shown (all p > 0.3). Neither half precision nor
deciding while the arm moves costs a noticeable amount of success. With 5 denoising steps, diffusion
takes 73 ms instead of 116 ms in the 7 W mode and succeeds about as often.

## 5 Discussion

In a fixed cell, with the robot, table, lights and cameras mounted in place and little human
intervention, a camera should rarely move. There I would choose the more accurate policy and monitor
the setup instead of accepting about 10 points less success. Rare does not mean never: a loose mount
or a replaced camera is enough, and one degree already costs about 38 points. Drift should therefore
be checked directly, for example with a fixed marker in the camera image. The first pass yield (FPY)
is a second signal, but it reacts late to small errors and does not show the cause. Varied cameras
make more sense where the setup changes often.

Speed points the same way. An attempt takes about as long with varied cameras, but more attempts
fail, so each good part takes about 20% longer. Without errors, diffusion succeeds about as often as
ACT, but needs about seven times longer for each decision. On the Jetson Orin Nano both are fast
enough for this task, but ACT leaves more time and computing power for other work.

Why do varied cameras cost accuracy when nothing is wrong? With fixed cameras, a spot in the image
always means the same place on the table. With varied cameras, the policy also has to work out where
the camera is, and it is never told. A small mistake there moves the estimated hole position, and
with 1 mm of clearance that is enough to miss. Most failures are indeed missed holes. This is a
likely explanation, not a tested one. More demonstrations might reduce the cost, since the policy
has more to learn from the same 400 layouts.

A success rate measured on a perfect setup is not enough to approve a policy. Two diffusion runs
that both solve 96% without errors solve 28 and 74% once the wrist camera is 5 mm off. Before a
policy is used, I would therefore also test it with each camera slightly moved. This has to be
repeated after every new training run, because the same settings and data can lead to a different
tolerance.

Why does diffusion depend more on the wrist camera? That camera moves with the gripper and gets new
close-up views near the hole, while the front camera always sees the scene from the same place. One
idea was that diffusion simply takes more of these views, so a wrong view misleads it more often.
The test in section 4.4 supports this only for ACT. At the same rate of 1.1 s, the second runs of
both policies are equally good with the wrist camera 5 mm off, but the first runs are far apart. The
reason remains open.

On a real robot I would combine several signals, because each one shows something different. This
list is a proposal. Only the time per part was looked at in these tests:

| Signal | What it can show | When it reacts |
|---|---|---|
| Position of a fixed marker in each camera image | a moved or turned camera | early |
| Image brightness | a failing lamp, changed light, wrong exposure | early |
| Image sharpness | a dirty lens, lost focus | early |
| Insertion force, or motor current as a substitute | a peg that is slightly off, worn parts | early |
| Commanded against actual joint position | wear, a slipping joint | early |
| Time per part, compared with what is normal for the start position | a slipping gripper, blocked movement | depends on the fault |
| Repeat attempts per part | growing problems of any kind, not the cause | late |
| First pass yield (FPY) | the overall result, not the cause | late |

The marker, brightness and sharpness can be checked in the start pose before each attempt, so a bad
image can stop the robot before a part is damaged. They need no extra hardware apart from the
marker. Repeat attempts should be counted separately: if a second attempt succeeds, the final yield
still looks good while the first pass yield already drops.

Time alone would not have warned in these tests. When the front camera was turned by 1°, the success
of ACT fell from 93 to about 55%, but the successful attempts still took 7.5 s instead of 7.6 s. The
scripted expert gives each movement a fixed duration, however far it has to go, and the policies
copy that pace.

None of these policies is ready for production. They were trained in simulation only and would need
demonstrations from the real cell, safety limits outside the model and a new test there. The
tolerances measured in this way could then set the limits at which the monitoring raises an alarm.

## 6 Limitations

- Simulation only. Nothing here has been tested on a real arm.
- On the Jetson, only one training run per policy was tested, and only without calibration errors.
- One task, one peg, one robot.
- Two training runs per setting. They show whether an effect repeats, but not reliably how much
  it varies between runs. ACT with fixed cameras has only one run at 400,000 steps.
- All runs use the same 400 demonstrated layouts. A new set of demonstrations was not tested.
- Errors are tested one at a time. Real setups have several at once.
- ACT and diffusion differ in more than the method, for example in how often they look at the
  images. The comparison is between these two policies, not between the methods in general.

## 7 Conclusion

A learned policy should be tested with a slightly wrong setup before it is used, not only with a
perfect one. In these tests, policies trained with fixed cameras solved more than 90% of the
layouts, but only 25 to 58% when the front camera was turned by 1°. The normal success rate did not
show this, and neither did the time per part. It did not even separate two diffusion runs that later
failed on different errors.

Varied cameras in training are one way to make a policy more tolerant, at the price of about 10
points. In a fixed cell, monitoring the setup is the better choice. In both cases the test comes
first, because it shows how much error a policy tolerates and when the monitoring has to raise an
alarm. The next step is the same calibration test on a real arm.

## Appendix: Amount of data and training

Before the runs above, ACT was trained on 100 demonstrations with fixed cameras. All three columns
use the same 100 unseen layouts and one run each (seed 1000).

| | 100 demos, 100k steps | 400 demos, 100k steps | 400 demos, 200k steps |
|---|---|---|---|
| Passes through the data | 33 | 8 | 16 |
| Unseen layouts (95% interval) | 60% (50-69) | 86% (78-91) | 95% (89-98) |
| Training layouts (95% interval) | 85% (77-91) | 91% (84-95) | 99% (95-100) |
| Never touched the peg | 5 | 0 | 0 |
| Did not lift the peg | 14 | 4 | 0 |
| Missed the hole | 21 | 10 | 5 |

![ACT success on training and unseen layouts over the training steps](assets/plots/training.png)

*Figure 4: Success during training with 100 and 400 demonstrations. Shaded areas are 95% intervals.*

More demonstrations gave the larger gain (31 layouts newly solved, 5 newly failed, p < 0.001),
although each one was seen only a quarter as often. Doubling the steps solved 11 more layouts and
lost 2 (p = 0.02). What is left are missed holes, where only 1 mm of clearance is available.

## References

1. Zhao, Kumar, Levine, Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
2. Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* 2023. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
3. Laskey et al. *DART: Noise Injection for Robust Imitation Learning.* 2017. [arXiv:1703.09327](https://arxiv.org/abs/1703.09327)
4. Tobin et al. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* 2017. [arXiv:1703.06907](https://arxiv.org/abs/1703.06907)
5. Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* 2020. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
