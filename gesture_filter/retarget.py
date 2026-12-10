"""Move a G1 arm motion onto another robot by matching arm directions, not joint angles.

Joint angles do not transfer between robots: axes, order, zero poses and ranges differ (the H1 and T1 have four arm
joints, the G1 and Apollo seven). What does transfer is where the arm points. For every frame and arm the source
gives two unit vectors in the world frame (shoulder → elbow and elbow → hand); the target gets the same directions
scaled to its own upper-arm and forearm lengths, measured from its own shoulder. Damped least squares then finds the
target's shoulder and elbow angles that put its elbow and hand there, inside the joint limits, warm-started from the
previous frame so the solution does not jump between equivalent arm configurations.

Wrist joints are not retargeted (held at zero, inside their range): the gestures carry meaning in where the hand
goes, and the robots' wrists and hands differ too much for the angles to mean the same thing.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .robots import SIDES, Robot

IK_JOINTS = 4          # shoulder pitch/roll/yaw (or their equivalent) and elbow, per arm
HAND_WEIGHT = 1.0
ELBOW_WEIGHT = 0.5
DAMPING = 1e-3         # Levenberg-Marquardt damping
POSTURE = 1e-4         # weak pull to the rest posture: picks one answer when several fit equally well
TOL = 1e-5             # rad, stop iterating when the update is this small


def arm_directions(robot: Robot, q_frames: np.ndarray) -> dict[str, np.ndarray]:
    """{side: (T, 2, 3)} unit vectors shoulder→elbow and elbow→hand for each frame."""
    out = {s: np.zeros((len(q_frames), 2, 3)) for s in SIDES}
    for t, q in enumerate(q_frames):
        kp = robot.keypoints(q)
        for s in SIDES:
            sh, el, ha = kp[s]
            u, f = el - sh, ha - el
            out[s][t] = u / np.linalg.norm(u), f / np.linalg.norm(f)
    return out


class Retargeter:
    def __init__(self, target: Robot, iterations: int = 60, posture: np.ndarray | None = None):
        self.r = target
        self.iterations = iterations
        self.nominal = np.clip(np.zeros(target.n), target.lower, target.upper)
        self.posture = self.nominal if posture is None else posture
        m = target.model
        self._jp = np.zeros((3, m.nv))
        self._jr = np.zeros((3, m.nv))
        self.ik_cols = {s: np.arange(target.side_slice[s].start, target.side_slice[s].start + IK_JOINTS)
                        for s in SIDES}

    def _jac(self, side, which):
        r = self.r
        b, _ = r.points[side][which]
        mujoco.mj_jac(r.model, r.data, self._jp, self._jr, r.point(side, which), b)
        return self._jp[:, r.dadr[self.ik_cols[side]]].copy()

    def targets(self, dirs_t):
        """Elbow and hand targets for one frame from the two source directions per side."""
        r = self.r
        r.forward(self.nominal)
        out = {}
        for s in SIDES:
            l1, l2 = r.arm_lengths[s]
            sh = r.point(s, "shoulder")
            el = sh + dirs_t[s][0] * l1
            out[s] = (el, el + dirs_t[s][1] * l2)
        return out

    def solve_frame(self, q0, goals, iterations=None):
        """Warm-started from q0 (the previous frame), so the arm stays on the same branch."""
        r, q = self.r, q0.copy()
        for _ in range(iterations or self.iterations):
            r.forward(q)
            mujoco.mj_comPos(r.model, r.data)          # mj_jac needs the com-based quantities
            step = 0.0
            for s in SIDES:
                el_goal, ha_goal = goals[s]
                e = np.concatenate([ELBOW_WEIGHT * (el_goal - r.point(s, "elbow")),
                                    HAND_WEIGHT * (ha_goal - r.point(s, "hand"))])
                J = np.vstack([ELBOW_WEIGHT * self._jac(s, "elbow"), HAND_WEIGHT * self._jac(s, "hand")])
                cols = self.ik_cols[s]
                A = J.T @ J + (DAMPING + POSTURE) * np.eye(len(cols))
                dq = np.linalg.solve(A, J.T @ e + POSTURE * (self.posture[cols] - q[cols]))
                new = np.clip(q[cols] + dq, r.lower[cols], r.upper[cols])
                step = max(step, float(np.abs(new - q[cols]).max()))
                q[cols] = new
            if step < TOL:
                break
        return q

    def __call__(self, dirs: dict[str, np.ndarray], start: np.ndarray | None = None):
        """dirs from arm_directions() → (T, n) joint angles and per-frame hand / elbow error (m)."""
        T = len(dirs["left"])
        q = (self.posture if start is None else start).copy()
        out = np.zeros((T, self.r.n))
        err = np.zeros((T, 2))                  # worst side: [elbow, hand]
        for t in range(T):
            goals = self.targets({s: dirs[s][t] for s in SIDES})
            q = self.solve_frame(q, goals, iterations=300 if t == 0 else None)
            out[t] = q
            self.r.forward(q)
            err[t] = [max(np.linalg.norm(goals[s][0] - self.r.point(s, "elbow")) for s in SIDES),
                      max(np.linalg.norm(goals[s][1] - self.r.point(s, "hand")) for s in SIDES)]
        return out, err


def retarget(source: Robot, target: Robot, q_source: np.ndarray, rest: np.ndarray | None = None):
    """(T, 14) G1 arm angles → (T, target.n) target arm angles and a fidelity summary.

    rest: the target's rest pose (from retargeting the source rest); the solver starts there and prefers postures
    near it. Same robot: the angles are copied (no information is lost, the error is zero)."""
    if target.name == source.name:
        return q_source.copy(), {"method": "copy", "hand_err_p95": 0.0, "hand_err_max": 0.0, "elbow_err_p95": 0.0}
    q, err = Retargeter(target, posture=rest)(arm_directions(source, q_source), start=rest)
    reach = max(sum(target.arm_lengths[s]) for s in SIDES)
    return q, {"method": "ik",
               "hand_err_p95": float(np.percentile(err[:, 1], 95) / reach),
               "hand_err_max": float(err[:, 1].max() / reach),
               "elbow_err_p95": float(np.percentile(err[:, 0], 95) / reach)}
