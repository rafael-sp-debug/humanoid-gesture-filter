# humanoid-gesture-filter — text-prompted gestures, retargeted to several humanoids and kept only if the physics allows them

Type what the robot should do with its arms ("raises the right hand and waves hello", "points to the left"), and
this pipeline generates candidate motions with **Kimodo**, NVIDIA's text-to-motion diffusion model, moves them onto
four different humanoid robots, and runs every candidate through a **two-level physics filter in MuJoCo**. What
comes out is, per robot, the gestures that robot can play without leaving its joint range, hitting itself, asking
its motors for more torque than they have, or shaking, plus a report that says why everything else was rejected.

The generator is good at *human* motion: it moves at human speed, brings the hands to the face, claps, crosses
the arms. A robot body is not a human body, and every robot is different. The filter is the part that turns a
pile of plausible motions into a library a robot can actually run, and the same 64 clips give very different
libraries on different robots: 12 of 16 gestures survive on the Unitree G1 and H1, 10 on the Booster T1, and 2 on
the Apptronik Apollo model, each for its own reasons.

Retargeting does not copy joint angles, which mean nothing across robots with 4 or 7 arm joints and different
axes. It copies **where the arm points** (shoulder → elbow and elbow → hand directions), lays those directions
out with the target's own arm lengths, and solves for the joint angles with damped-least-squares inverse
kinematics. The filter then measures the robot's own model: limits and torque limits from its MJCF, collision
shapes from its body tree, dynamics from MuJoCo's inverse dynamics and a 1 kHz closed-loop simulation.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-physics_filter-4B6BFB)
![Kimodo](https://img.shields.io/badge/NVIDIA_Kimodo-text--to--motion-76B900?logo=nvidia&logoColor=white)
![Robots](https://img.shields.io/badge/Robots-G1_%7C_H1_%7C_T1_%7C_Apollo-555555)
![Tests](https://img.shields.io/badge/tests-15_passing-2E7D32)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

---

## Demo

![The same Kimodo motion on four robots, with the filter's verdict under each one](docs/media/filter_demo.gif)

*The same Kimodo candidate played by each robot (its prepared, filtered trajectory), with the verdict underneath:
green passes both levels, red is rejected with the most important reason first. Shown: welcome (Apollo rejected:
too much torque), point right, and clap (rejected on every robot: the forearms collide).
Full video with six gestures: [docs/media/filter_demo.mp4](docs/media/filter_demo.mp4) (41 s).*

| | |
|---|---|
| **Task** | Turn text prompts into arm gestures that a specific humanoid can play safely |
| **Generator** | Kimodo-G1-RP-v1 (kinematic motion diffusion, Unitree G1 skeleton), 4 candidates per prompt, start and end pinned to a rest pose |
| **Robots** | Unitree G1 (7-DoF arms), Unitree H1 (4-DoF), Booster T1 (4-DoF), Apptronik Apollo (7-DoF), from MuJoCo Menagerie; one entry adds another |
| **Retargeting** | Arm-direction matching + damped-least-squares IK, warm-started frame to frame |
| **Filter, level A** | Joint limits, speed, acceleration, jerk, torque by inverse dynamics, self-collision depth, rest pose, visible motion, reach |
| **Filter, level B** | 1 kHz simulation of PD + gravity/friction-compensated motors with torque limits: tracking error, saturation, shaking above 5 Hz |
| **Output** | Best passing candidate per gesture and robot as 50 Hz joint angles, and a CSV with every metric of every candidate |
| **Compute** | Generation on a GPU (≈ 17 GB, or ≈ 3 GB with the text encoder on CPU); everything else on a CPU, ≈ 0.2 s per candidate and robot |

---

## How it works

![Architecture: Kimodo generates candidates once; each robot retargets, prepares and filters them](docs/architecture.svg)

| Module | Role | Inputs | Outputs |
|---|---|---|---|
| `scripts/generate_kimodo.py` | Text → motion with Kimodo, start/end pinned to Kimodo's own idle pose | `gestures.yaml` | `data/kimodo_g1/<gesture>.npz` (4 × T × 36 G1 qpos, 30 fps), `rest.npz` |
| `gesture_filter/robots.py` | Robot descriptions; builds the fixed-base, arms-only MuJoCo model; reads limits, torque limits and collision shapes from the MJCF | Menagerie MJCF | `Robot` (model, limits, keypoints, collision pairs) |
| `gesture_filter/retarget.py` | G1 arm motion → any robot by arm directions + IK | G1 arm angles | target arm angles, hand error |
| `gesture_filter/motion.py` | Blend into rest, resample to 50 Hz, smooth, slow down up to 2× | arm angles at 30 fps | 50 Hz trajectory, slow-down factor |
| `gesture_filter/checks.py` | Level A (kinematics, inverse dynamics, collision) and level B (closed-loop simulation) | 50 Hz trajectory | metrics, failed checks, verdict |
| `scripts/run_filter.py` | Runs everything for every robot, keeps the best candidate per gesture | candidates | `results/` |
| `gesture_filter/render.py`, `scripts/render_demo.py` | Side-by-side MuJoCo renders with the verdicts | results + candidates | MP4 / GIF |
| `docs/diagrams.py` | The diagrams and charts in this README, from `results/` | `results/summary.json` | SVG |
| `scripts/render_retargeting.py` | The retargeting figure, rendered on the simulated robots | one Kimodo frame | `docs/retargeting.png` |

### Retargeting

![Retargeting shown on the simulated robots: blue directions measured on the G1, orange goals on each target](docs/retargeting.png)

On the G1, Kimodo's native skeleton, the angles are copied: nothing is lost. For the other robots the source arm
gives two unit vectors per frame and side; the target's elbow goal is its own shoulder plus the first vector times
its upper-arm length, and the hand goal is the elbow goal plus the second times its forearm length. A
Levenberg–Marquardt step on the four shoulder/elbow joints of each arm moves elbow and hand toward the goals,
clipped to the joint limits, until the update is under 10⁻⁵ rad. Each frame starts from the previous solution, so
the arm stays on one branch instead of flipping between equivalent configurations. The hand error that remains
is reported as a fraction of arm length; it is the "cannot reach" check.

### Preparation

Kimodo pins the first and last frames to the rest pose, but only approximately (up to 0.3–0.5 rad on some
joints). Before any check, each trajectory is blended into the robot's rest pose over 0.3 s with a minimum-jerk
weight, resampled from 30 fps to the 50 Hz control rate, smoothed (40 ms Gaussian), and, if its fastest joint is
above 2.5 rad/s, played slower (time stretched, up to 2×) rather than cut. The slow-down factor is in the report.
Joint limits are *not* clamped: a gesture that leaves the range fails, it is not silently repaired.

---

## Validation

### The checks

Every threshold lives in `THRESHOLDS` in [`gesture_filter/checks.py`](gesture_filter/checks.py). They are
defaults for humanoid arm gestures, chosen before looking at the Kimodo results, not values measured on a physical
robot.

| Level | Check | Measured how | Fails when |
|---|---|---|---|
| A | Joint range | every sample against the joint range (narrowed by the actuator's control range) | any sample is outside |
| A | Speed | finite differences at 50 Hz | peak > 3.0 rad/s, or 95th percentile > 1.3 rad/s |
| A | Acceleration / jerk | second and third differences | peak acceleration > 30 rad/s², 99th-pct jerk > 200 rad/s³ |
| A | Torque | `mj_inverse` on the arms-only model (gravity, inertia, joint damping) | needs > 70 % of the actuator's limit |
| A | Hand hits the body | signed distance (`mj_geomDistance`) between forearm/hand and trunk, head, legs | goes > 1 cm deeper than at rest |
| A | Arms collide | the same, forearm/hand against the other arm | > 1 cm deeper than at rest |
| A | Rest pose | first and last frame against the rest pose | > 0.1 rad on any joint |
| A | Visible | largest joint range of motion (one-off gestures only) | < 0.3 rad |
| A | Reach | retargeted hand vs. the source direction (95th pct) | > 10 % of the arm length |
| B | Tracking | 1 kHz sim, PD + gravity and friction feed-forward, torques clipped at the limit | error > 0.15 rad peak or > 0.05 rad RMS |
| B | Saturation | the same simulation | any 1 ms step at the torque limit |
| B | Shaking | tracking error above 5 Hz, RMS in sliding 1 s windows | > 0.004 rad |

Collision depth is measured *relative to the rest pose* because coarse collision capsules often overlap a little
at rest already (the G1's hand capsule sits against its thigh). Only going deeper counts, so the same rule works
on every robot without per-robot tuning.

Level B uses the controller most arm joints actually run: stiffness proportional to what the actuator can deliver
(kp = 3 × torque limit per rad, kd = 0.06 × kp) plus feed-forward of gravity and of the joint's known damping and
dry friction. Inertia is left to the PD loop, so fast or abrupt motion shows up as lag; a reference the motor
cannot follow shows up as saturation.

### Negative controls

A filter that passes everything proves nothing. `tests/test_filter.py` builds gestures that must fail, each for
one known reason, and checks that the filter names that reason:

| Hand-made gesture | Expected | Result |
|---|---|---|
| Smooth reach, G1, and retargeted to H1, T1 and Apollo | passes, hand error < 10 % | ✅ passes on all four |
| Elbow driven 1.9 rad past rest (beyond its stop) | `joint_limits` | ✅ |
| Forearm swung into the trunk | `hits_body` | ✅ |
| Forearms crossed in front of the chest | `arms_collide` | ✅ |
| A 0.1 rad twitch | `too_small` | ✅ |
| 1.6 rad reach in 2 s with slow-down disabled | `speed`; passes the speed check once the preparation slows it | ✅ |
| 9 Hz, ±1.1° ripple on a smooth reach | `jerk` (level A) and `vibrates` (level B) | ✅ |
| Stops before getting back to rest | `not_at_rest` | ✅ |
| Arm straight out vs. hanging | torque at the shoulder > 3× | ✅ |
| 1 Hz vs. 12 Hz sine in the shake metric | ≈ 0 vs. amplitude/√2 | ✅ |

```
$ MENAGERIE_DIR=~/mujoco_menagerie python -m pytest -q
15 passed in 3.5s
```

---

## Technical approach

- **Generate once, filter per robot.** Kimodo runs on a GPU and costs seconds per prompt; the filter runs on a
  CPU in a fraction of a second per candidate. Splitting them means the expensive step is done once and a new
  robot, threshold or retargeting change only reruns the cheap part. The candidates are plain NumPy files, so the
  filter never imports Kimodo.
- **Several candidates per prompt, keep the best.** A diffusion model gives a different motion for every seed,
  and whether one passes is partly luck (a hand that brushes the hip in one sample clears it in another). Four
  candidates per prompt and "best passing, lowest jerk" turns per-candidate pass rates of 31–38 % on three robots
  into 63–75 % of gestures kept.
- **Pin both ends to rest.** Kimodo accepts full-body keyframe constraints; pinning the first and last frame to its
  own idle pose (generated from "stands still with both arms relaxed") means every gesture starts and ends where
  the robot waits, so gestures can be chained without a transition planner. The preparation step removes the small
  error the soft constraint leaves.
- **Retarget directions, not angles.** Angles only transfer between identical kinematic chains. Arm directions
  transfer to anything with a shoulder, an elbow and a hand, and they carry what makes a gesture readable (where
  the hand goes). Wrists are not retargeted: without fingers they add little to these gestures and their axes
  differ the most between robots.
- **Read the robot from its model, not from a table.** Joint ranges, torque limits (force range of position
  actuators, control range × gain of torque motors), collision shapes (group 3 geoms, sorted by the body tree into
  forearm, arm and body) and damping all come from the MJCF. Adding a robot is one `RobotSpec` with joint names
  and three body names.
- **Two levels, because they catch different things.** Level A says whether the motion is *possible* (limits,
  geometry, torque with perfect control). Level B says whether a realistic controller can *follow* it: a motion can
  need only 60 % of the torque and still lag 0.13 rad behind on a heavily damped arm, or shake when a reference has
  a sharp corner.
- **Slow down, do not clip.** A gesture that is too fast keeps its shape when played slower; clipping the speed
  or the joint angles changes where the hand goes. The stretch is capped at 2× so a 3.5 s gesture never takes more
  than 7 s, and the factor is reported.
- **Every rejection has a reason.** The report has every metric of every candidate; the renders put the reason on
  screen. That is what makes the thresholds debatable and tunable instead of a black box.

---

## Installation

```bash
git clone https://github.com/rafael-sp-debug/humanoid-gesture-filter.git
cd humanoid-gesture-filter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# robot models
git clone https://github.com/google-deepmind/mujoco_menagerie.git ~/mujoco_menagerie
export MENAGERIE_DIR=~/mujoco_menagerie
```

The 64 Kimodo candidates used for the results are in `data/kimodo_g1/`, so the filter, the tests and the renders
run without a GPU. To generate new ones you need Kimodo itself (CUDA GPU; see its
[installation guide](https://research.nvidia.com/labs/sil/projects/kimodo/docs/getting_started/installation.html);
the text encoder needs access to Meta-Llama-3-8B-Instruct on Hugging Face):

```bash
pip install "git+https://github.com/nv-tlabs/kimodo.git"
```

Tested with MuJoCo 4.1, NumPy 2.5, Python 3.12 (filter) and Kimodo at commit `58e7818`, PyTorch 2.13 + CUDA 13
(generation, on a Jetson AGX Thor).

---

## Usage

```bash
# 1. generate (GPU machine): 4 candidates per prompt in gestures.yaml
python scripts/generate_kimodo.py --catalog gestures.yaml --out data/kimodo_g1 --samples 4

# 2. retarget + filter for every robot (CPU)
python scripts/run_filter.py --always-b

# 3. see it (headless rendering: MUJOCO_GL=egl)
MUJOCO_GL=egl python scripts/render_demo.py --gestures welcome point_right clap \
    --out docs/media/filter_demo.mp4 --gif docs/media/filter_demo.gif

# 4. regenerate the diagrams and charts from results/
python docs/diagrams.py
MUJOCO_GL=egl python scripts/render_retargeting.py --gesture point_right
```

| Script | Argument | Default | Meaning |
|---|---|---|---|
| `generate_kimodo.py` | `--samples` | 4 | candidates per prompt |
| | `--steps` | 100 | diffusion steps |
| | `--only` | – | only gestures whose id contains this text |
| `run_filter.py` | `--robots` | all four | any of `unitree_g1 unitree_h1 apptronik_apollo booster_t1` |
| | `--menagerie` | `$MENAGERIE_DIR` | MuJoCo Menagerie checkout |
| | `--always-b` | off | run level B even when level A already failed (full metrics, slower) |
| | `--only` | – | only gestures whose id contains this text |
| `render_demo.py` | `--gestures` | – | gesture ids to show, in order |
| | `--gif`, `--gif-gestures`, `--gif-step` | –, 3, 3 | also write a lighter GIF of the first gestures |

A gesture in `gestures.yaml`:

```yaml
- id: point_left
  prompt: "A person standing still points to the left with the left arm extended, then lowers it."
  seconds: 3.5
  kind: once          # once: needs a visible peak; loop: low-energy background motion
  expect: left arm extended to the robot's left
```

Playing a kept gesture on a robot (50 Hz, joint names included):

```python
import numpy as np
g = np.load("results/accepted/unitree_g1/point_left.npz")
for q in g["q"]:                         # (T, 14) joint angles, order in g["joints"]
    send_arm_targets(dict(zip(g["joints"], q)))   # your robot's arm interface, 50 Hz
```

Adding a robot: one entry in `ROBOTS` in [`gesture_filter/robots.py`](gesture_filter/robots.py) with the arm joint
names (shoulder to wrist), the shoulder and elbow bodies, and the body plus offset of the hand point. Limits,
torques and collision shapes are read from its MJCF.

---

## Results

16 prompts × 4 Kimodo candidates = 64 clips, the same for every robot. Filter with `--always-b`.

![Gestures kept and candidates passing per robot](docs/kept.svg)

| Robot | Arm DoF | Gestures kept | Candidates passing | Filter time (64 candidates) |
|---|---|---|---|---|
| Unitree G1 | 7 | **12 / 16** | 24 / 64 | 9.9 s |
| Unitree H1 | 4 | **12 / 16** | 24 / 64 | 10.8 s |
| Booster T1 | 4 | **10 / 16** | 20 / 64 | 13.0 s |
| Apptronik Apollo | 7 | **2 / 16** | 3 / 64 | 12.3 s |

![Number of candidates failing each check, per robot](docs/failures.svg)

Per gesture (✅ n/4 = candidates that pass; ❌ = the two most frequent reasons none did):

| Gesture | G1 | H1 | T1 | Apollo |
|---|---|---|---|---|
| wave hello | ❌ too fast, jerky | ❌ too fast, jerky | ❌ too fast, jerky | ❌ reach, torque |
| welcome | ✅ 3/4 | ✅ 2/4 | ✅ 2/4 | ❌ reach, torque |
| point left | ✅ 1/4 | ❌ too fast, jerky | ❌ too fast, jerky | ❌ torque, saturates |
| point right | ✅ 2/4 | ✅ 2/4 | ✅ 1/4 | ❌ torque, saturates |
| point forward | ✅ 2/4 | ✅ 1/4 | ✅ 1/4 | ❌ torque, saturates |
| explain | ✅ 3/4 | ✅ 1/4 | ✅ 2/4 | ❌ torque, saturates |
| emphasize | ✅ 2/4 | ✅ 2/4 | ✅ 1/4 | ❌ torque, saturates |
| shrug | ✅ 1/4 | ✅ 1/4 | ❌ too fast | ❌ reach, torque |
| big | ✅ 3/4 | ✅ 4/4 | ✅ 4/4 | ❌ torque, saturates |
| small | ✅ 4/4 | ✅ 3/4 | ✅ 3/4 | ✅ 2/4 |
| think | ✅ 1/4 | ✅ 3/4 | ✅ 4/4 | ❌ arms collide, reach |
| clap | ❌ arms collide, too fast | ❌ too fast, jerky | ❌ too fast, jerky | ❌ arms collide, torque |
| hand on chest | ❌ too fast | ✅ 1/4 | ❌ too fast | ✅ 1/4 |
| farewell | ✅ 1/4 | ✅ 2/4 | ✅ 1/4 | ❌ reach, torque |
| raise both | ❌ too fast, jerky | ❌ too fast, jerky | ❌ too fast, jerky | ❌ reach, torque |
| idle talk | ✅ 1/4 | ✅ 2/4 | ✅ 1/4 | ❌ torque, saturates |

What the numbers say:

- **Speed is the main gap between human and robot motion.** Kimodo's motions peak at 3–9 rad/s on some joint
  (raising both arms: up to 18 rad/s in one sample, a frame-to-frame jump). Even after slowing down 2×, speed is the
  most common rejection on the G1, H1 and T1. Waving, clapping and raising both arms are lost on all of them
  for that reason.
- **Contact gestures are rejected on purpose.** Clapping makes the forearms meet; the filter has no notion of
  "intended contact", so a gesture whose meaning *is* touching fails unless a less literal candidate exists
  (hand on chest passes on the H1 only because one candidate keeps the hand just off the chest).
- **Fewer joints did not mean fewer gestures.** The 4-DoF H1 keeps as many as the 7-DoF G1: arm-direction
  retargeting needs only shoulder and elbow, and the H1's larger, slower-moving arm and 40 N·m shoulders take the
  same motion comfortably.
- **The Apollo result is about its simulation model.** The Menagerie Apollo gives its arm joints 17–35 N·m·s/rad of
  viscous damping; at 2 rad/s that alone is ~70 N·m, more than the 67 N·m limit of its shoulder rotation actuator,
  so most motions fail "torque" and level B saturates. Its shoulder rotation also spans only ±27°, which is the
  "cannot reach" share. Whether the real robot behaves like that model is outside what this repo can test.
- **Generation:** Kimodo-G1-RP-v1, 100 diffusion steps, 4 samples per call: 24–30 s per prompt for 4 clips of
  3–4 s on a Jetson AGX Thor, 15.4 GiB peak GPU memory. Filter: ≈ 0.2 s per candidate and robot on one laptop CPU
  core, level B included.

---

## Strengths & limitations

**Strengths**

- Robot-agnostic: the four robots differ in size (1.2 to 1.7 m), arm DoF (4 or 7), joint layout and actuators,
  and are handled by the same code; their limits, torques and shapes come from their models.
- Each rejection comes with a measured reason, and the CSV has every metric, so thresholds can be argued about.
- Negative controls prove each check fires for the case it exists for.
- The expensive generation step is separate; filtering 64 candidates on four robots takes under a minute on a CPU.

**Limitations**

- **Not validated on a physical robot.** The thresholds are reasonable defaults and the models come from
  Menagerie; neither has been calibrated against measured joint trajectories or torques. A real deployment needs
  that calibration (for instance tracking error and torque logs from known-good gestures) before trusting a pass.
- **Fixed base, arms only.** Legs, waist and head are held rigid; balance is assumed to be the robot's own
  controller's job. A gesture that shifts the centre of mass a lot is not checked for balance.
- **No intended contact.** Clapping, hand-on-chest or touching the face are treated as collisions.
- **Wrists and hands are not retargeted**, so gestures whose meaning is in the hand shape (thumbs up, counting
  with fingers) are out of scope.
- **Retargeting uses one source skeleton** (Kimodo's G1). Kimodo's human-skeleton models (SOMA) would be a more
  neutral source; the retargeter only needs shoulder, elbow and hand positions, so swapping the source is local
  to `retarget.arm_directions`.
- **Speed thresholds are uniform across joints.** Wrists are usually lighter and faster than shoulders; per-joint
  limits from each robot's datasheet would be more accurate.

---

## Project structure

```
humanoid-gesture-filter/
├── gestures.yaml                 # the 16 text prompts
├── gesture_filter/
│   ├── robots.py                 # RobotSpec per robot; arms-only MuJoCo model; limits, torques, collision pairs
│   ├── retarget.py               # arm-direction matching + damped-least-squares IK
│   ├── motion.py                 # load Kimodo output; blend to rest, 50 Hz, smoothing, slow-down
│   ├── checks.py                 # level A, level B, THRESHOLDS, verdict
│   └── render.py                 # offscreen MuJoCo panels with the verdict
├── scripts/
│   ├── generate_kimodo.py        # GPU: text → candidates (Kimodo)
│   ├── run_filter.py             # CPU: retarget + filter every candidate on every robot
│   ├── render_demo.py            # side-by-side video / GIF
│   └── render_retargeting.py     # the retargeting figure on the simulated robots
├── data/kimodo_g1/               # the 64 generated candidates, rest pose, generation timings
├── results/
│   ├── candidates.csv            # every metric of every candidate on every robot
│   ├── summary.json              # per robot: kept, lost, failures by check
│   └── accepted/<robot>/*.npz    # best passing candidate per gesture, 50 Hz
├── tests/test_filter.py          # positive and negative controls
└── docs/
    ├── diagrams.py               # generates the SVGs below from results/
    ├── architecture.svg, kept.svg, failures.svg
    ├── retargeting.png           # rendered by scripts/render_retargeting.py
    └── media/                    # demo video and GIF, CREDITS.md
```

---

## Authors

- **Rafael Soto Padilla**

## References

1. NVIDIA. *Kimodo: kinematic motion diffusion* — technical report, models and code (Apache-2.0).
   https://research.nvidia.com/labs/sil/projects/kimodo/ · https://github.com/nv-tlabs/kimodo
2. NVIDIA. *Kimodo-G1-RP-v1* model card (NVIDIA Open Model License). https://huggingface.co/nvidia/Kimodo-G1-RP-v1
3. E. Todorov, T. Erez, Y. Tassa. "MuJoCo: A physics engine for model-based control." IROS 2012. https://mujoco.org
4. MuJoCo documentation: `mj_inverse`, `mj_geomDistance`, `MjSpec`. https://mujoco.readthedocs.io
5. K. Zakka et al. *MuJoCo Menagerie: A collection of high-quality simulation models for MuJoCo.* Google DeepMind,
   2022. https://github.com/google-deepmind/mujoco_menagerie
6. C. W. Wampler. "Manipulator inverse kinematic solutions based on vector formulations and damped least-squares
   methods." IEEE Transactions on Systems, Man, and Cybernetics, 1986. https://doi.org/10.1109/TSMC.1986.4308947
7. S. R. Buss. "Introduction to inverse kinematics with Jacobian transpose, pseudoinverse and damped least squares
   methods." 2004. https://www.math.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf
8. M. Gleicher. "Retargetting motion to new characters." SIGGRAPH 1998. https://doi.org/10.1145/280814.280820
9. T. Flash, N. Hogan. "The coordination of arm movements: an experimentally confirmed mathematical model."
   Journal of Neuroscience, 1985 (minimum-jerk blending). https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985
10. N. Hogan, D. Sternad. "Sensitivity of smoothness measures to movement duration, amplitude, and arrests."
    Journal of Motor Behavior, 2009 (jerk as a smoothness measure). https://doi.org/10.3200/35-09-004-RC

## License

Apache License 2.0 for the code. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The candidates in `data/kimodo_g1/` were generated with
Kimodo-G1-RP-v1, released under the NVIDIA Open Model License; read that licence before using them commercially.
Robot models are from MuJoCo Menagerie under their own licences (BSD-3-Clause for the Unitree G1 and H1,
Apache-2.0 for the Apptronik Apollo and Booster T1); see [docs/media/CREDITS.md](docs/media/CREDITS.md).
