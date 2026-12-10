"""Offscreen MuJoCo rendering of arm trajectories, one panel per robot, with the filter's verdict on each panel."""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .robots import Robot, RobotSpec, arms_only_spec

PASS = (22, 163, 74)        # green: passes both levels
FAIL = (220, 38, 38)        # red: rejected, with the reason
INK = (17, 24, 39)
MUTED = (75, 85, 99)
PAPER = (255, 255, 255)

# most telling reason first: what would hurt the robot, then what it cannot do, then style
PRIORITY = ["hits_body", "arms_collide", "joint_limits", "cannot_reach", "torque", "saturates", "tracking",
            "speed", "vibrates", "acceleration", "jerk", "not_at_rest", "too_small"]

PLAIN = {
    "joint_limits": "leaves joint range", "speed": "too fast", "acceleration": "jerky start/stop",
    "jerk": "jerky", "torque": "needs too much torque", "hits_body": "hand hits the body",
    "arms_collide": "arms collide", "not_at_rest": "does not end at rest", "too_small": "barely moves",
    "cannot_reach": "cannot reach the pose", "tracking": "cannot keep up", "saturates": "motors saturate",
    "vibrates": "shakes",
}


def font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for n in names:
        for d in ("/usr/share/fonts/truetype/dejavu/", ""):
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                pass
    return ImageFont.load_default()


class SceneRobot:
    """The arms-only robot with a floor, a light and a camera framed on the upper body."""

    def __init__(self, spec: RobotSpec, menagerie=None, width=320, height=400):
        self.robot = Robot(spec, menagerie)
        m0 = self.robot.model
        d0 = mujoco.MjData(m0)
        mujoco.mj_forward(m0, d0)
        foot = float(min(d0.geom_xpos[g][2] - m0.geom_rbound[g] for g in range(m0.ngeom) if m0.geom_rbound[g] > 0))
        spec_ = arms_only_spec(spec, menagerie)
        tex = spec_.add_texture(name="hgf_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.93, 0.94, 0.96],
                                rgb2=[0.86, 0.88, 0.91], width=300, height=300)
        spec_.add_texture(name="hgf_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                          builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.97, 0.98, 0.99],
                          rgb2=[0.84, 0.87, 0.91], width=256, height=256)
        mat = spec_.add_material(name="hgf_floor", texrepeat=[6, 6])
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        spec_.worldbody.add_geom(name="hgf_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
                                 pos=[0, 0, foot], material="hgf_floor", contype=0, conaffinity=0)
        spec_.worldbody.add_light(pos=[1.5, -1.0, 3.0], dir=[-0.4, 0.3, -1.0], diffuse=[0.55, 0.55, 0.55])
        spec_.worldbody.add_light(pos=[-1.0, 1.5, 2.5], dir=[0.3, -0.4, -1.0], diffuse=[0.35, 0.35, 0.35])
        spec_.visual.headlight.ambient = [0.3, 0.3, 0.3]
        spec_.visual.headlight.diffuse = [0.35, 0.35, 0.35]
        spec_.visual.global_.offwidth = max(width, 640)
        spec_.visual.global_.offheight = max(height, 480)
        self.model = spec_.compile()
        self.data = mujoco.MjData(self.model)
        jid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.robot.arm_joints]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jid])
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        mujoco.mj_forward(self.model, self.data)
        sh = self.robot.points["right"]["shoulder"][0]
        z = float(self.data.xpos[sh][2])
        height_m = z - foot
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.0, 0.0, z - 0.22 * height_m]
        self.cam.distance = 1.6 * height_m + 0.4
        self.cam.azimuth = 155.0
        self.cam.elevation = -8.0
        self.opt = mujoco.MjvOption()
        for g in range(6):
            self.opt.geomgroup[g] = 1 if g in (0, 1, 2) else 0

    def frame(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.cam, self.opt)
        return self.renderer.render()


def verdict_text(fails):
    """(first line, second line, colour)."""
    if not fails:
        return "passes", "", PASS
    order = sorted(fails, key=lambda f: PRIORITY.index(f) if f in PRIORITY else len(PRIORITY))
    plain = list(dict.fromkeys(PLAIN.get(f, f) for f in order))
    return "rejected: " + plain[0], ", ".join(plain[1:3]), FAIL


def panel(img: np.ndarray, label: str, sub: str, fails, t: float | None = None) -> Image.Image:
    """Robot render + name on top + verdict strip at the bottom."""
    im = Image.fromarray(img)
    w, h = im.size
    out = Image.new("RGB", (w, h + 74), PAPER)
    out.paste(im, (0, 30))
    dr = ImageDraw.Draw(out)
    dr.text((10, 6), label, font=font(17, True), fill=INK)
    dr.text((w - 10, 9), sub, font=font(12), fill=MUTED, anchor="ra")
    first, second, col = verdict_text(fails)
    dr.rectangle([0, h + 30, w, h + 74], fill=PAPER)
    dr.ellipse([10, h + 38, 24, h + 52], fill=col)
    dr.text((32, h + 36), first, font=font(14, True), fill=col)
    if second:
        dr.text((32, h + 55), "also: " + second, font=font(12), fill=MUTED)
    return out


def header(width: int, title: str, subtitle: str, t: float) -> Image.Image:
    im = Image.new("RGB", (width, 64), PAPER)
    dr = ImageDraw.Draw(im)
    dr.text((14, 8), title, font=font(20, True), fill=INK)
    dr.text((14, 36), subtitle, font=font(14), fill=MUTED)
    dr.text((width - 14, 12), f"{t:4.1f} s", font=font(16), fill=MUTED, anchor="ra")
    return im


def legend(width: int) -> Image.Image:
    im = Image.new("RGB", (width, 34), PAPER)
    dr = ImageDraw.Draw(im)
    x = 14
    dr.text((x, 9), "Colour key:", font=font(13, True), fill=INK)
    x += 96
    for col, text in ((PASS, "passes both checks (kinematics + simulated motors)"),
                      (FAIL, "rejected by the filter, with the reason")):
        dr.ellipse([x, 11, x + 12, 23], fill=col)
        dr.text((x + 18, 9), text, font=font(13), fill=MUTED)
        x += 26 + int(dr.textlength(text, font=font(13)))
    return im
