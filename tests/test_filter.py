"""The filter must accept a smooth gesture on every robot and reject each kind of bad gesture for the right reason.

Needs MuJoCo Menagerie: set MENAGERIE_DIR (the tests are skipped without it). No GPU, no Kimodo.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from gesture_filter import checks, motion, retarget, robots

pytestmark = pytest.mark.skipif(not (Path(os.environ.get("MENAGERIE_DIR", "mujoco_menagerie")) / "unitree_g1").is_dir(),
                                reason="MuJoCo Menagerie not found (set MENAGERIE_DIR)")

FPS = 30
# G1 arms relaxed: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw (left, then right)
REST = np.array([0.3, 0.15, 0, 0.4, 0, 0, 0, 0.3, -0.15, 0, 0.4, 0, 0, 0.0])
R_PITCH, R_ROLL, R_YAW, R_ELBOW = 7, 8, 9, 10
L_PITCH, L_ROLL, L_YAW, L_ELBOW = 0, 1, 2, 3


@pytest.fixture(scope="module")
def g1():
    return robots.load("unitree_g1")


@pytest.fixture(scope="module")
def g1_filter(g1):
    return checks.Filter(g1, REST, always_b=True)


def gesture(deltas, seconds=3.5, ramp=1.2):
    """Rest → offset by `deltas` (joint index → rad) → rest, with minimum-jerk ramps."""
    t = np.arange(int(seconds * FPS)) / FPS
    w = motion.min_jerk(np.clip(t / ramp, 0, 1)) * motion.min_jerk(np.clip((t[-1] - t) / ramp, 0, 1))
    q = np.repeat(REST[None], len(t), axis=0)
    for j, d in deltas.items():
        q[:, j] = REST[j] + w * d
    return q


SMOOTH = {R_PITCH: -1.2, R_ELBOW: 0.6}


def run(filt, q, **prep):
    q50, _ = motion.prepare(q, REST, FPS, **prep)
    return filt(q50, "once")


def test_smooth_gesture_passes_on_g1(g1_filter):
    res = run(g1_filter, gesture(SMOOTH))
    assert res["passed"], res


@pytest.mark.parametrize("name", ["unitree_h1", "apptronik_apollo", "booster_t1"])
def test_smooth_gesture_retargets_and_passes(g1, name):
    target = robots.load(name)
    rest = retarget.retarget(g1, target, REST[None])[0][0]
    q, info = retarget.retarget(g1, target, gesture(SMOOTH), rest)
    assert info["hand_err_p95"] < 0.10, info
    q50, _ = motion.prepare(q, rest, FPS)
    res = checks.Filter(target, rest)(q50, "once", info)
    assert res["passed"], (name, res["fails_a"], res["fails_b"])


def test_same_robot_is_copied(g1):
    q = gesture(SMOOTH)
    out, info = retarget.retarget(g1, g1, q)
    assert info["method"] == "copy" and np.array_equal(out, q)


@pytest.mark.parametrize("deltas, reason", [
    ({R_ELBOW: 1.9}, "joint_limits"),                                  # elbow past its stop
    ({R_ROLL: 0.6, R_ELBOW: 1.4}, "hits_body"),                        # forearm swung into the trunk
    ({L_ROLL: -0.55, L_YAW: -0.3, L_ELBOW: 1.3,
      R_ROLL: 0.55, R_YAW: 0.3, R_ELBOW: 1.3}, "arms_collide"),        # forearms crossed in front of the chest
    ({R_PITCH: -0.1}, "too_small"),                                    # nobody would notice it
])
def test_bad_gesture_is_rejected_for_the_right_reason(g1_filter, deltas, reason):
    res = run(g1_filter, gesture(deltas))
    assert not res["passed"]
    assert reason in res["fails_a"], res["fails_a"]


def test_too_fast_is_rejected_when_not_slowed_down(g1_filter):
    fast = gesture({R_PITCH: -1.6, R_ELBOW: 0.8}, seconds=2.0, ramp=0.6)
    res = run(g1_filter, fast, speed_cap=99.0)
    assert "speed" in res["fails_a"], res["metrics"]["vel_max"]
    # the same motion played slower by the preparation step passes the speed check
    assert "speed" not in run(g1_filter, fast)["fails_a"]


def test_shaking_is_caught(g1_filter):
    q50, _ = motion.prepare(gesture(SMOOTH), REST, FPS)
    t = np.arange(len(q50)) / motion.RATE
    env = motion.min_jerk(np.clip(t / 0.5, 0, 1)) * motion.min_jerk(np.clip((t[-1] - t) / 0.5, 0, 1))
    q50[:, R_PITCH] += 0.02 * np.sin(2 * np.pi * 9 * t) * env      # 9 Hz, ±1.1°
    res = g1_filter(q50, "once")
    assert "jerk" in res["fails_a"] and "vibrates" in res["fails_b"], res


def test_not_ending_at_rest_is_caught(g1_filter):
    q = gesture({R_PITCH: -1.0})
    q[-20:] = q[-20]                                                 # stops before getting back
    q50 = motion.smooth(motion.resample(q, FPS))                    # no anchoring
    assert "not_at_rest" in g1_filter(q50, "once")["fails_a"]


def test_torque_grows_with_reach(g1):
    a = checks.LevelA(g1, REST)
    hang = np.repeat(REST[None], 5, axis=0)
    reach = hang.copy()
    reach[:, R_PITCH], reach[:, R_ELBOW] = -1.57, 0.0                 # arm straight out in front
    tau = lambda q: np.abs(a.inverse_dynamics(q, 0 * q, 0 * q)[:, R_PITCH]).max()   # noqa: E731
    assert tau(reach) > 3 * tau(hang)


def test_preparation_ends_exactly_at_rest():
    q = gesture(SMOOTH)
    q[0] += 0.05
    q[-1] -= 0.05
    out, info = motion.prepare(q, REST, FPS)
    assert np.allclose(out[0], REST) and np.allclose(out[-1], REST)
    assert info["slowed_by"] >= 1.0


def test_vibration_metric_separates_frequencies():
    t = np.arange(400) / 200.0
    slow = 0.01 * np.sin(2 * np.pi * 1 * t)[:, None]
    fast = 0.01 * np.sin(2 * np.pi * 12 * t)[:, None]
    assert checks.high_pass_rms(slow, 200.0) < 1e-3
    assert abs(checks.high_pass_rms(fast, 200.0) - 0.01 / np.sqrt(2)) < 1e-3
