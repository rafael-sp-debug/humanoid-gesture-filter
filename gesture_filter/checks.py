"""The physics filter: two levels of checks on a prepared 50 Hz arm trajectory.

Level A, kinematics and inverse dynamics (no simulation, fast):
  joint limits, speed / acceleration / jerk, torque needed (MuJoCo inverse dynamics against the actuator limit),
  self-collision (signed distance between collision shapes), starting and ending at rest, a visible motion, and,
  for retargeted robots, how faithfully the hand follows the source.

Level B, closed loop (simulation):
  the robot is simulated at 1 kHz tracking the trajectory with a PD controller plus gravity and joint-friction
  compensation (what a typical arm joint controller does; inertia is left to the PD), torques clipped at the actuator limit, joint damping, friction and armature as
  the model has them. It catches what level A cannot: lag, saturation and shaking.

A candidate passes when it fails nothing in either level. Every threshold is in THRESHOLDS with the reason for it;
they are defaults for humanoid gestures, not values measured on a physical robot.
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np

from .motion import RATE, derivatives
from .robots import SIDES, Robot

THRESHOLDS = {
    # level A
    "out_of_limits": 0.0,     # fraction of samples outside the joint range: any is a fail (no clamping)
    "vel_max": 3.0,           # rad/s, fastest joint at any moment
    "vel_p95": 1.3,           # rad/s, a gesture that is fast all the time, not only at one peak
    "acc_max": 30.0,          # rad/s²
    "jerk_p99": 200.0,        # rad/s³, catches jumps and jitter that speed alone misses
    "torque_ratio": 0.70,     # torque needed / actuator limit, leaves 30 % for disturbances and model error
    "body_depth": 0.010,      # m, forearm/hand into trunk, head or legs, beyond what the rest pose already has
    "arms_depth": 0.010,      # m, one arm into the other, beyond the rest pose
    "rest_error": 0.10,       # rad, first and last frame against the rest pose
    "range_min": 0.30,        # rad, a one-off gesture must move some joint at least this much
    "hand_err_p95": 0.10,     # fraction of arm length: retargeted hand misses the source direction
    # level B
    "track_max": 0.15,        # rad, worst tracking error of any joint
    "track_rms": 0.05,        # rad
    "saturation": 0.0,        # fraction of 1 kHz steps with some arm torque at the actuator limit
    "vibration": 0.004,       # rad, RMS of the tracking error above 5 Hz (worst joint, worst 1 s window)
}

SIM_DT = 0.001
VIB_HZ = 5.0


# ---------------------------------------------------------------------------------------------------- level A
class LevelA:
    def __init__(self, robot: Robot, rest: np.ndarray):
        self.r = robot
        self.rest = rest
        m = robot.model
        self._fromto = np.zeros(6)
        # rest-pose distance of every pair: a shape that already overlaps at rest (coarse capsules) is only
        # penalised for going deeper
        robot.forward(rest)
        self.rest_dist = {k: np.array([mujoco.mj_geomDistance(m, robot.data, a, b, 1.0, self._fromto)
                                       for a, b in pairs]) for k, pairs in robot.pairs.items()}
        # inverse dynamics without contact or joint-limit forces: only what the motors must supply
        self.id_model = _copy_without(m, contact=True, limit=True)
        self.id_data = mujoco.MjData(self.id_model)

    def inverse_dynamics(self, q, v, a):
        """(T, n) torques the arm joints need to follow q with velocity v and acceleration a."""
        m, d, r = self.id_model, self.id_data, self.r
        tau = np.zeros_like(q)
        for t in range(len(q)):
            d.qpos[r.qadr] = q[t]
            d.qvel[r.dadr] = v[t]
            d.qacc[r.dadr] = a[t]
            mujoco.mj_inverse(m, d)
            tau[t] = d.qfrc_inverse[r.dadr]
        return tau

    def depth(self, q, every=2):
        """Worst extra penetration per group (m, ≥ 0) over the clip, and the pair responsible."""
        r, m = self.r, self.r.model
        worst = {k: (0.0, None) for k in r.pairs}
        for t in range(0, len(q), every):
            r.forward(q[t])
            for k, pairs in r.pairs.items():
                base = np.minimum(self.rest_dist[k], 0.0)
                for i, (a, b) in enumerate(pairs):
                    dist = mujoco.mj_geomDistance(m, r.data, a, b, 0.2, self._fromto)
                    extra = base[i] - dist            # > 0: deeper than at rest (or touching when clear at rest)
                    if extra > worst[k][0]:
                        worst[k] = (float(extra), f"{r.geom_name(a)} / {r.geom_name(b)}")
        return worst

    def __call__(self, q, kind="once", retarget_info=None):
        r = self.r
        v, a, j = derivatives(q)
        tau = self.inverse_dynamics(q, v, a)
        depth = self.depth(q)
        outside = (q < r.lower - 1e-6) | (q > r.upper + 1e-6)
        margin = np.minimum(q - r.lower, r.upper - q)
        met = {
            "out_of_limits": float(outside.mean()),
            "limit_margin": float(margin.min()),
            "vel_max": float(np.abs(v).max()),
            "vel_p95": float(np.percentile(np.abs(v), 95)),
            "acc_max": float(np.abs(a).max()),
            "jerk_p99": float(np.percentile(np.abs(j), 99)),
            "torque_ratio": float((np.abs(tau) / r.torque_limit).max()),
            "torque_joint": r.arm_joints[int((np.abs(tau) / r.torque_limit).max(axis=0).argmax())],
            "body_depth": depth["body"][0], "body_pair": depth["body"][1],
            "arms_depth": depth["arms"][0], "arms_pair": depth["arms"][1],
            "rest_error": float(max(np.abs(q[0] - self.rest).max(), np.abs(q[-1] - self.rest).max())),
            "range": float(np.ptp(q, axis=0).max()),
            "hand_err_p95": float((retarget_info or {}).get("hand_err_p95", 0.0)),
        }
        return met, tau


def fails_a(met, kind="once", th=THRESHOLDS):
    f = []
    if met["out_of_limits"] > th["out_of_limits"]:
        f.append("joint_limits")
    for k, name in (("vel_max", "speed"), ("vel_p95", "speed"), ("acc_max", "acceleration"),
                    ("jerk_p99", "jerk"), ("torque_ratio", "torque")):
        if met[k] > th[k] and name not in f:
            f.append(name)
    if met["body_depth"] > th["body_depth"]:
        f.append("hits_body")
    if met["arms_depth"] > th["arms_depth"]:
        f.append("arms_collide")
    if met["rest_error"] > th["rest_error"]:
        f.append("not_at_rest")
    if kind == "once" and met["range"] < th["range_min"]:
        f.append("too_small")
    if met["hand_err_p95"] > th["hand_err_p95"]:
        f.append("cannot_reach")
    return f


# ---------------------------------------------------------------------------------------------------- level B
def _copy_without(m, contact=False, limit=False):
    """Copy of the model with contact and/or joint-limit constraints switched off."""
    out = copy.copy(m)
    if contact:
        out.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if limit:
        out.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_LIMIT
    return out


def pd_gains(robot: Robot):
    """Stiffness proportional to what each actuator can deliver: 0.2 rad of error asks for 60 % of the limit."""
    kp = 3.0 * robot.torque_limit
    kd = 0.06 * kp
    return kp, kd


def high_pass_rms(err, rate, cutoff=VIB_HZ, window_s=1.0):
    """Worst-joint RMS of err above `cutoff` Hz, worst over sliding windows of `window_s` (no dilution)."""
    n = len(err)
    if n < 8:
        return 0.0
    t = np.arange(n)
    detr = err - (err[0] + (err[-1] - err[0]) * (t / (n - 1))[:, None])     # remove the end-to-end line
    spec = np.fft.rfft(detr, axis=0)
    spec[np.fft.rfftfreq(n, 1.0 / rate) < cutoff] = 0.0
    hp = np.fft.irfft(spec, n=n, axis=0)
    w = max(8, int(window_s * rate))
    if n <= w:
        return float(np.sqrt((hp**2).mean(axis=0)).max())
    c = np.cumsum(np.vstack([np.zeros((1, hp.shape[1])), hp**2]), axis=0)
    win = (c[w:] - c[:-w]) / w
    return float(np.sqrt(win.max(axis=0)).max())


class LevelB:
    def __init__(self, robot: Robot):
        self.r = robot
        self.m = _copy_without(robot.model, contact=True)   # contact is level A's job; joint stops stay on
        self.m.opt.timestep = SIM_DT
        self.d = mujoco.MjData(self.m)
        self.kp, self.kd = pd_gains(robot)

    def gravity(self, q):
        """(T, n) torque that holds each pose still: the controller's feed-forward."""
        r, m, d = self.r, self.m, self.d
        out = np.zeros_like(q)
        for t in range(len(q)):
            d.qpos[r.qadr] = q[t]
            d.qvel[:] = 0.0
            d.qacc[:] = 0.0
            mujoco.mj_inverse(m, d)
            out[t] = d.qfrc_inverse[r.dadr]
        return out

    def __call__(self, q):
        r, m, d = self.r, self.m, self.d
        v = derivatives(q)[0]
        # feed-forward: gravity, plus the joint's known viscous damping and dry friction (smoothed sign)
        dof = r.dadr
        tau_ff = self.gravity(q) + m.dof_damping[dof] * v + m.dof_frictionloss[dof] * np.tanh(v / 0.05)
        steps_per = int(round(1.0 / (RATE * SIM_DT)))
        n_steps = (len(q) - 1) * steps_per
        mujoco.mj_resetData(m, d)
        d.qpos[r.qadr] = q[0]
        mujoco.mj_forward(m, d)
        record = max(1, steps_per // 4)                     # keep 200 Hz
        err, sat_steps = [], 0
        lim = r.torque_limit
        for k in range(n_steps):
            i, s = divmod(k, steps_per)
            w = s / steps_per
            q_ref = (1 - w) * q[i] + w * q[i + 1]
            v_ref = (1 - w) * v[i] + w * v[i + 1]
            ff = (1 - w) * tau_ff[i] + w * tau_ff[i + 1]
            tau = ff + self.kp * (q_ref - d.qpos[r.qadr]) + self.kd * (v_ref - d.qvel[r.dadr])
            if np.any(np.abs(tau) >= lim):
                sat_steps += 1
            d.qfrc_applied[r.dadr] = np.clip(tau, -lim, lim)
            mujoco.mj_step(m, d)
            if k % record == 0:
                err.append(q_ref - d.qpos[r.qadr])
        err = np.array(err)
        return {
            "track_max": float(np.abs(err).max()),
            "track_rms": float(np.sqrt((err**2).mean(axis=0)).max()),
            "saturation": sat_steps / max(n_steps, 1),
            "vibration": high_pass_rms(err, RATE * 4),
        }


def fails_b(met, th=THRESHOLDS):
    f = []
    if met["track_max"] > th["track_max"] or met["track_rms"] > th["track_rms"]:
        f.append("tracking")
    if met["saturation"] > th["saturation"]:
        f.append("saturates")
    if met["vibration"] > th["vibration"]:
        f.append("vibrates")
    return f


class Filter:
    """Both levels for one robot. Level B runs only when level A passes, unless always_b is set."""

    def __init__(self, robot: Robot, rest: np.ndarray, always_b: bool = False):
        self.robot, self.rest = robot, rest
        self.a, self.b = LevelA(robot, rest), LevelB(robot)
        self.always_b = always_b

    def __call__(self, q, kind="once", retarget_info=None):
        met, tau = self.a(q, kind, retarget_info)
        fa = fails_a(met, kind)
        fb = []
        if not fa or self.always_b:
            met.update(self.b(q))
            fb = fails_b(met)
        return {"metrics": met, "fails_a": fa, "fails_b": fb, "passed": not fa and not fb,
                "level_b_run": not fa or self.always_b}


__all__ = ["THRESHOLDS", "LevelA", "LevelB", "Filter", "fails_a", "fails_b", "SIDES"]
