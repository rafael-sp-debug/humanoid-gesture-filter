#!/usr/bin/env python3
"""Explain retargeting with the simulated robots: one Kimodo frame on the G1 and the same frame on the others.

  MUJOCO_GL=egl python scripts/render_retargeting.py --gesture point_right --out docs/retargeting.png

On the source (G1) the two measured arm directions are drawn in blue; on every target the goals built from them
(its own shoulder + the same directions x its own arm lengths) are drawn in orange, and the hand the IK reached is a
green dot. The robot bodies are drawn semi-transparent so the arrows stay visible.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_filter import motion, render, retarget, robots  # noqa: E402

BLUE = (0.15, 0.49, 0.88, 1.0)       # source directions
ORANGE = (0.96, 0.45, 0.19, 1.0)     # goals on the target
GREEN = (0.0, 0.72, 0.58, 1.0)       # hand reached by IK
WHITE = (1.0, 1.0, 1.0, 1.0)


def add_geom(scene, gtype, size, pos, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    scene.ngeom += 1
    return g


def add_arrow(scene, a, b, rgba, width=0.012):
    """Shaft (capsule) from a to b, with an arrow head over the last 30 %."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = add_geom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, [width, 0, 0], a, rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
    h = add_geom(scene, mujoco.mjtGeom.mjGEOM_ARROW, [2.6 * width, 2.6 * width, 1], a, rgba)
    if h is not None:
        mujoco.mjv_connector(h, mujoco.mjtGeom.mjGEOM_ARROW, 2.6 * width, a + 0.7 * (b - a), b)


def fade(model, alpha=0.35):
    """Make the robot see-through so the arrows inside the arm stay visible."""
    model.mat_rgba[:, 3] = np.minimum(model.mat_rgba[:, 3], alpha)
    model.geom_rgba[:, 3] = np.minimum(model.geom_rgba[:, 3], alpha)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hgf_floor")
    model.geom_rgba[floor, 3] = 1.0
    m = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "hgf_floor")
    model.mat_rgba[m, 3] = 1.0


def draw(sr, q, goals=None, reached=True, source=False):
    """Render one robot at pose q with the keypoints and arrows on top."""
    d, r = sr.data, sr.robot
    d.qpos[sr.qadr] = q
    mujoco.mj_forward(sr.model, d)
    r.forward(q)
    sr.renderer.update_scene(d, sr.cam, sr.opt)
    sc = sr.renderer.scene
    for side in robots.SIDES:
        sh, el, ha = (r.point(side, k) for k in ("shoulder", "elbow", "hand"))
        if source:
            add_arrow(sc, sh, el, BLUE)
            add_arrow(sc, el, ha, BLUE)
        else:
            eg, hg = goals[side]
            add_arrow(sc, sh, eg, ORANGE)
            add_arrow(sc, eg, hg, ORANGE)
            add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.032, 0, 0], ha, GREEN)
        for p in (sh, el):
            add_geom(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.026, 0, 0], p, WHITE)
    return sr.renderer.render()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--menagerie")
    ap.add_argument("--data", default=ROOT / "data/kimodo_g1")
    ap.add_argument("--gesture", default="point_right")
    ap.add_argument("--candidate", type=int, default=0)
    ap.add_argument("--out", default=ROOT / "docs/retargeting.png")
    ap.add_argument("--width", type=int, default=330)
    ap.add_argument("--height", type=int, default=420)
    args = ap.parse_args()

    rest_src, cands = motion.load_gestures(args.data)
    c = next(x for x in cands if x.gesture == args.gesture and x.index == args.candidate)
    src = robots.load("unitree_g1", args.menagerie)
    # the frame where the hands are farthest from rest: the peak of the gesture
    far = [max(np.linalg.norm(src.keypoints(q)[s][2] - src.keypoints(rest_src)[s][2]) for s in robots.SIDES)
           for q in c.arms]
    t = int(np.argmax(far))
    dirs = retarget.arm_directions(src, c.arms[t:t + 1])

    panels = []
    for name in ("unitree_g1", "unitree_h1", "booster_t1", "apptronik_apollo"):
        sr = render.SceneRobot(robots.ROBOTS[name], args.menagerie, args.width, args.height)
        fade(sr.model)
        r = sr.robot
        # frame the upper body: same apparent arm size on every robot
        r.forward(np.clip(np.zeros(r.n), r.lower, r.upper))
        sh = r.point("right", "shoulder")
        reach = sum(r.arm_lengths["right"])
        sr.cam.lookat[:] = [0.0, sh[1] - 0.25 * reach, sh[2] - 0.3 * reach]
        sr.cam.distance = 4.0 * reach
        sr.cam.azimuth, sr.cam.elevation = 170.0, -6.0
        if name == "unitree_g1":
            img = draw(sr, c.arms[t], source=True)
            sub = "source: Kimodo's own skeleton"
        else:
            rest = retarget.retarget(src, r, rest_src[None])[0][0]
            q, info = retarget.retarget(src, r, c.arms[: t + 1], rest)
            goals = retarget.Retargeter(r, posture=rest).targets({s: dirs[s][0] for s in robots.SIDES})
            img = draw(sr, q[-1], goals)
            r.forward(q[-1])
            miss = max(np.linalg.norm(goals[s][1] - r.point(s, "hand")) for s in robots.SIDES)
            sub = f"hand within {miss * 100:.1f} cm of the goal"
        panels.append((r.spec.label, f"{r.spec.arm_dof}-DoF arms", sub, img))

    W = sum(p[3].shape[1] for p in panels) + 3 * 12 + 48
    H = 96 + args.height + 70 + 96
    out = Image.new("RGB", (W, H), render.PAPER)
    dr = ImageDraw.Draw(out)
    f = render.font
    dr.text((24, 18), "Retargeting: copy where the arm points, not the joint angles", font=f(22, True),
            fill=render.INK)
    dr.text((24, 52), f"One frame of the Kimodo “{args.gesture.replace('_', ' ')}” gesture. "
                      "1  measure the two arm directions on the G1.  2  lay them out from each robot's own shoulder "
                      "with its own arm lengths.  3  IK moves the arm there.", font=f(14), fill=render.MUTED)
    x = 24
    for i, (label, dof, sub, img) in enumerate(panels):
        y = 96
        dr.text((x, y), label, font=f(17, True), fill=render.INK)
        dr.text((x + img.shape[1], y + 3), dof, font=f(12), fill=render.MUTED, anchor="ra")
        out.paste(Image.fromarray(img), (x, y + 28))
        dr.rectangle([x, y + 28, x + img.shape[1] - 1, y + 28 + img.shape[0] - 1], outline=(229, 231, 235))
        dr.text((x, y + 36 + img.shape[0]), sub, font=f(13), fill=render.MUTED)
        if i == 0:
            ax = x + img.shape[1] + 2
            dr.text((ax - 4, y + 28 + img.shape[0] // 2 - 12), "→", font=f(26, True), fill=render.MUTED)
        x += img.shape[1] + 12 + (24 if i == 0 else 0)
    # colour key
    ky = 96 + args.height + 82
    dr.text((24, ky), "Colour key:", font=f(13, True), fill=render.INK)
    kx = 120
    for col, text in (((38, 125, 224), "arm directions measured on the source (shoulder → elbow → hand)"),
                      ((244, 114, 48), "elbow and hand goals on the target: same directions, its own lengths"),
                      ((0, 184, 148), "hand the IK reached"), ((255, 255, 255), "shoulder / elbow")):
        dr.ellipse([kx, ky + 2, kx + 13, ky + 15], fill=col, outline=(107, 114, 128))
        dr.text((kx + 19, ky), text, font=f(13), fill=render.MUTED)
        kx += 40 + int(dr.textlength(text, font=f(13)))
        if kx > W - 300:
            kx, ky = 120, ky + 24
    dr.text((24, H - 26), "Wrists are not retargeted (held at zero). Joint angles alone would not transfer: these robots "
                          "have 4 or 7 arm joints with different axes, order, zero pose and range.",
            font=f(12), fill=render.MUTED)
    out.save(args.out)
    print(f"wrote {args.out} ({out.size[0]}x{out.size[1]}), frame {t} of {len(c.arms)}")


if __name__ == "__main__":
    main()
