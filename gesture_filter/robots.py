"""Robot descriptions and the fixed-base, arms-only MuJoCo model every check runs on.

A robot is described by its MJCF file (from MuJoCo Menagerie) and, per arm, the joint names from the shoulder out
and three points: shoulder (origin of the first arm body), elbow (origin of the forearm body) and hand (a point on
the last arm body). Everything else (joint limits, torque limits, collision shapes, masses) is read from the model,
so adding a robot is one RobotSpec entry.

The model is cut down to what an arm gesture needs: the floating base and every joint that is not an arm joint are
removed (legs, waist and head become rigid in their zero pose) and the actuators are dropped, because the closed-loop
check applies its own torques. Gravity, masses, armature, damping and friction stay as the model has them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

SIDES = ("left", "right")


@dataclass(frozen=True)
class ArmSpec:
    joints: tuple[str, ...]          # shoulder → wrist
    shoulder: str                    # body whose origin is the shoulder point
    elbow: str                       # body whose origin is the elbow point
    hand: str                        # body that carries the hand point
    hand_offset: tuple[float, float, float]   # hand point in that body's frame


@dataclass(frozen=True)
class RobotSpec:
    name: str
    label: str
    mjcf: str                        # path inside MuJoCo Menagerie
    left: ArmSpec
    right: ArmSpec
    licence: str
    notes: str = ""
    # shown in reports; not used by any check
    arm_dof: int = field(default=0)


def _g1_arm(side):
    s = side
    return ArmSpec(
        joints=tuple(f"{s}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                                 "wrist_roll", "wrist_pitch", "wrist_yaw")),
        shoulder=f"{s}_shoulder_pitch_link", elbow=f"{s}_elbow_link", hand=f"{s}_wrist_yaw_link",
        hand_offset=(0.06, 0.0, 0.0))


def _h1_arm(side):
    s = side
    return ArmSpec(
        joints=tuple(f"{s}_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")),
        shoulder=f"{s}_shoulder_pitch_link", elbow=f"{s}_elbow_link", hand=f"{s}_elbow_link",
        hand_offset=(0.28, 0.0, -0.015))


def _apollo_arm(side):
    s = side[0]
    return ArmSpec(
        joints=tuple(f"{s}_{j}" for j in ("shoulder_aa", "shoulder_ie", "shoulder_fe", "elbow_fe",
                                          "wrist_roll", "wrist_yaw", "wrist_pitch")),
        shoulder=f"{s}_shoulder_aa_link", elbow=f"{s}_elbow_fe_link", hand=f"{s}_wrist_pitch_link",
        hand_offset=(0.0, 0.0, -0.11))


def _t1_arm(side):
    s, S, k = side, side.capitalize(), (1.0 if side == "left" else -1.0)
    return ArmSpec(
        joints=tuple(f"{S}_{j}" for j in ("Shoulder_Pitch", "Shoulder_Roll", "Elbow_Pitch", "Elbow_Yaw")),
        shoulder=f"A{S[0]}1", elbow=f"{s}_hand_link", hand=f"{s}_hand_link",
        hand_offset=(0.0, k * 0.2, 0.0))


ROBOTS = {
    "unitree_g1": RobotSpec(
        "unitree_g1", "Unitree G1", "unitree_g1/g1.xml", _g1_arm("left"), _g1_arm("right"),
        licence="BSD-3-Clause (Unitree Robotics), via MuJoCo Menagerie", arm_dof=7,
        notes="Kimodo's native skeleton: joint angles are copied, not retargeted."),
    "unitree_h1": RobotSpec(
        "unitree_h1", "Unitree H1", "unitree_h1/h1.xml", _h1_arm("left"), _h1_arm("right"),
        licence="BSD-3-Clause (Unitree Robotics), via MuJoCo Menagerie", arm_dof=4,
        notes="No wrist: only elbow and hand positions are matched."),
    "apptronik_apollo": RobotSpec(
        "apptronik_apollo", "Apptronik Apollo", "apptronik_apollo/apptronik_apollo.xml",
        _apollo_arm("left"), _apollo_arm("right"), licence="Apache-2.0, via MuJoCo Menagerie", arm_dof=7,
        notes="Narrow shoulder internal/external rotation range (±27°)."),
    "booster_t1": RobotSpec(
        "booster_t1", "Booster T1", "booster_t1/t1.xml", _t1_arm("left"), _t1_arm("right"),
        licence="Apache-2.0, via MuJoCo Menagerie", arm_dof=4,
        notes="1.2 m tall; 18 N·m arm actuators."),
}


def menagerie_dir(path: str | os.PathLike | None = None) -> Path:
    p = Path(path or os.environ.get("MENAGERIE_DIR", "mujoco_menagerie")).expanduser()
    if not (p / "unitree_g1").is_dir():
        raise FileNotFoundError(f"MuJoCo Menagerie not found at {p}: clone https://github.com/google-deepmind/"
                                "mujoco_menagerie and pass --menagerie or set MENAGERIE_DIR")
    return p


def _torque_limit(m: mujoco.MjModel, act: int) -> float:
    """Largest torque the model's own actuator can apply, in N·m."""
    gear = abs(m.actuator_gear[act, 0])
    if m.actuator_forcelimited[act]:
        return float(np.max(np.abs(m.actuator_forcerange[act])) * gear)
    if m.actuator_ctrllimited[act] and m.actuator_biastype[act] == mujoco.mjtBias.mjBIAS_NONE:
        return float(np.max(np.abs(m.actuator_ctrlrange[act])) * m.actuator_gainprm[act, 0] * gear)
    raise ValueError(f"cannot read a torque limit for actuator {act}")


def arms_only_spec(spec: RobotSpec, menagerie=None) -> mujoco.MjSpec:
    """The robot's MJCF with only the arm joints left (fixed base, rigid legs, waist and head) and no actuators."""
    out = mujoco.MjSpec.from_file(str(menagerie_dir(menagerie) / spec.mjcf))
    keep = set(spec.left.joints + spec.right.joints)
    for a in list(out.actuators):
        out.delete(a)
    for j in list(out.joints):
        if j.name not in keep:
            out.delete(j)
    for k in list(out.keys):
        out.delete(k)
    return out


class Robot:
    """Fixed-base, arms-only model of one robot, plus the data every check needs."""

    def __init__(self, spec: RobotSpec, menagerie: str | os.PathLike | None = None):
        self.spec = spec
        path = menagerie_dir(menagerie) / spec.mjcf
        full = mujoco.MjModel.from_xml_path(str(path))
        self.arm_joints = list(spec.left.joints + spec.right.joints)

        # limits from the full model: joint range, narrowed by a position actuator's control range
        lim, tau = {}, {}
        for a in range(full.nu):
            j = full.actuator_trnid[a, 0]
            name = mujoco.mj_id2name(full, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name in self.arm_joints:
                tau[name] = _torque_limit(full, a)
                lo, hi = full.jnt_range[j]
                if full.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_NONE and full.actuator_ctrllimited[a]:
                    lo, hi = max(lo, full.actuator_ctrlrange[a, 0]), min(hi, full.actuator_ctrlrange[a, 1])
                lim[name] = (lo, hi)
        missing = [j for j in self.arm_joints if j not in tau]
        if missing:
            raise ValueError(f"{spec.name}: no actuator for {missing}")

        self.model = arms_only_spec(spec, menagerie).compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        assert m.nq == m.nv == len(self.arm_joints), (spec.name, m.nq)

        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.arm_joints]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.lower = np.array([lim[j][0] for j in self.arm_joints])
        self.upper = np.array([lim[j][1] for j in self.arm_joints])
        self.torque_limit = np.array([tau[j] for j in self.arm_joints])
        self.n = len(self.arm_joints)
        self.side_slice = {"left": slice(0, len(spec.left.joints)),
                           "right": slice(len(spec.left.joints), self.n)}

        body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        arms = {"left": spec.left, "right": spec.right}
        self.points = {s: {"shoulder": (body(a.shoulder), np.zeros(3)), "elbow": (body(a.elbow), np.zeros(3)),
                           "hand": (body(a.hand), np.array(a.hand_offset, float))} for s, a in arms.items()}
        for s in SIDES:
            for k, (b, _) in self.points[s].items():
                if b < 0:
                    raise ValueError(f"{spec.name}: body for {s} {k} not found")

        # collision shapes: the model's collision geoms (group 3), sorted by where they sit in the body tree
        def subtree(b):
            out, todo = set(), [b]
            while todo:
                x = todo.pop()
                out.add(x)
                todo += [c for c in range(m.nbody) if m.body_parentid[c] == x and c != x]
            return out
        coll = [g for g in range(m.ngeom) if m.geom_group[g] == 3]
        arm_bodies = {s: subtree(self.points[s]["shoulder"][0]) for s in SIDES}
        fore_bodies = {s: subtree(self.points[s]["elbow"][0]) for s in SIDES}
        self.geoms = {
            "forearm": {s: [g for g in coll if m.geom_bodyid[g] in fore_bodies[s]] for s in SIDES},
            "arm": {s: [g for g in coll if m.geom_bodyid[g] in arm_bodies[s]] for s in SIDES},
            "body": [g for g in coll if not any(m.geom_bodyid[g] in arm_bodies[s] for s in SIDES)],
        }
        # pairs that matter for a gesture: forearm and hand against the trunk, head and legs, and against the
        # other arm. The upper arm is not checked against the trunk: it is attached to it.
        self.pairs = {"body": [(a, b) for s in SIDES for a in self.geoms["forearm"][s] for b in self.geoms["body"]],
                      "arms": [(a, b) for a in self.geoms["forearm"]["left"] for b in self.geoms["arm"]["right"]]
                              + [(a, b) for a in self.geoms["forearm"]["right"] for b in self.geoms["arm"]["left"]
                                 if b not in self.geoms["forearm"]["left"]]}

    @property
    def name(self):
        return self.spec.name

    def set(self, q, dq=None, ddq=None):
        d = self.data
        d.qpos[self.qadr] = q
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        if dq is not None:
            d.qvel[self.dadr] = dq
        if ddq is not None:
            d.qacc[self.dadr] = ddq

    def forward(self, q):
        self.set(q)
        mujoco.mj_kinematics(self.model, self.data)

    def point(self, side, which):
        b, off = self.points[side][which]
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ off

    def keypoints(self, q):
        """{side: (shoulder, elbow, hand)} in the world frame (fixed base: the robot faces +x, z up)."""
        self.forward(q)
        return {s: np.stack([self.point(s, k) for k in ("shoulder", "elbow", "hand")]) for s in SIDES}

    @cached_property
    def arm_lengths(self):
        """(upper arm, forearm) per side at the zero pose, in metres."""
        kp = self.keypoints(np.clip(np.zeros(self.n), self.lower, self.upper))
        return {s: (float(np.linalg.norm(p[1] - p[0])), float(np.linalg.norm(p[2] - p[1]))) for s, p in kp.items()}

    def geom_name(self, g):
        m = self.model
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or \
            f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])}#{g}"


def load(name: str, menagerie=None) -> Robot:
    return Robot(ROBOTS[name], menagerie)
