#!/usr/bin/env python3
"""Render the same Kimodo motion on every robot, side by side, with the filter's verdict under each robot.

  MUJOCO_GL=egl python scripts/render_demo.py --menagerie ~/mujoco_menagerie \
      --gestures small welcome point_right think clap raise_both --out docs/media/filter_demo.mp4

For each gesture it picks the candidate that passes on the most robots, plays each robot's prepared trajectory
(the one the checks measured, including any slow-down) and holds the rest pose while the slower robots finish.
Needs results/candidates.csv from scripts/run_filter.py.
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_filter import motion, render, retarget, robots  # noqa: E402


def ffmpeg_exe():
    """ffmpeg on PATH, or the one bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def pick(rows, gesture, names):
    """Candidate passing on the most robots; ties go to the lowest index."""
    score = {}
    for r in rows:
        if r["gesture"] == gesture and r["robot"] in names:
            score.setdefault(int(r["candidate"]), 0)
            score[int(r["candidate"])] += r["passed"] == "True"
    return max(sorted(score), key=lambda c: score[c])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--menagerie")
    ap.add_argument("--data", default=ROOT / "data/kimodo_g1")
    ap.add_argument("--results", default=ROOT / "results/candidates.csv")
    ap.add_argument("--robots", nargs="+", default=list(robots.ROBOTS))
    ap.add_argument("--gestures", nargs="+", required=True)
    ap.add_argument("--out", default=ROOT / "docs/media/filter_demo.mp4")
    ap.add_argument("--gif", help="also write a GIF here (half size)")
    ap.add_argument("--gif-gestures", type=int, default=3, help="how many gestures go into the GIF")
    ap.add_argument("--gif-step", type=int, default=3, help="keep every n-th video frame in the GIF")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=400)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.results)))
    rest_src, cands = motion.load_gestures(args.data)
    by_key = {(c.gesture, c.index): c for c in cands}
    src = robots.load("unitree_g1", args.menagerie)
    scenes = [render.SceneRobot(robots.ROBOTS[n], args.menagerie, args.width, args.height) for n in args.robots]
    rests = [retarget.retarget(src, s.robot, rest_src[None])[0][0] for s in scenes]

    frames, gif_frames = [], []
    for gi, g in enumerate(args.gestures):
        ci = pick(rows, g, args.robots)
        cand = by_key[(g, ci)]
        trajs, verdicts = [], []
        for s, rest in zip(scenes, rests):
            q, _ = retarget.retarget(src, s.robot, cand.arms, rest)
            q, _ = motion.prepare(q, rest, cand.fps)
            trajs.append(q)
            row = next(r for r in rows if r["robot"] == s.robot.name and r["gesture"] == g
                       and int(r["candidate"]) == ci)
            verdicts.append(row["fails"].split())
        seconds = max(len(q) for q in trajs) / motion.RATE + 0.6
        subtitle = f"Kimodo prompt: “{cand.prompt}”  (candidate {ci + 1} of 4)"
        for k in range(int(seconds * args.fps)):
            t = k / args.fps
            panels = []
            for s, q, rest, fails in zip(scenes, trajs, rests, verdicts):
                i = min(int(round(t * motion.RATE)), len(q) - 1)
                sub = f"{s.robot.spec.arm_dof}-DoF arms"
                panels.append(render.panel(s.frame(q[i]), s.robot.spec.label, sub, fails))
            w = sum(p.width for p in panels)
            img = Image.new("RGB", (w, 64 + panels[0].height + 34), render.PAPER)
            img.paste(render.header(w, g.replace("_", " "), subtitle, t), (0, 0))
            x = 0
            for p in panels:
                img.paste(p, (x, 64))
                x += p.width
            img.paste(render.legend(w), (0, 64 + panels[0].height))
            frames.append(np.asarray(img))
            if args.gif and gi < args.gif_gestures and k % args.gif_step == 0:
                gif_frames.append(img.resize((img.width // 2, img.height // 2), Image.LANCZOS))
        print(f"{g}: candidate {ci}, {seconds:.1f} s, verdicts {[' '.join(v) or 'pass' for v in verdicts]}",
              flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    ff = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{w}x{h}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-crf", "28", "-preset", "slow", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    for f in frames:
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames) / args.fps:.1f} s)")
    if args.gif:
        # one palette per frame keeps the green and red verdict dots exact
        pal = [f.quantize(colors=96, method=Image.Quantize.FASTOCTREE) for f in gif_frames]
        pal[0].save(args.gif, save_all=True, append_images=pal[1:], duration=int(1000 * args.gif_step / args.fps), loop=0,
                    optimize=False)
        print(f"wrote {args.gif} ({Path(args.gif).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
