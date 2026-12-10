#!/usr/bin/env python3
"""Retarget every Kimodo candidate to every robot, run the physics filter and keep the best per gesture.

  python scripts/run_filter.py --menagerie ~/mujoco_menagerie            # all robots
  python scripts/run_filter.py --robots unitree_g1 booster_t1 --only wave

Writes:
  results/candidates.csv          one row per robot x candidate: verdict, failed checks, metrics
  results/summary.json            per robot: gestures kept, candidates passed, failures by check
  results/accepted/<robot>/<gesture>.npz
                                  the best passing candidate (lowest jerk), 50 Hz joint angles ready to play,
                                  with joint names and its metrics
CPU only; no GPU and no Kimodo needed.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_filter import motion, retarget, robots  # noqa: E402
from gesture_filter.checks import THRESHOLDS, Filter  # noqa: E402

COLUMNS = ["robot", "gesture", "candidate", "passed", "fails", "slowed_by", "seconds", "hand_err_p95",
           "vel_max", "vel_p95", "acc_max", "jerk_p99", "torque_ratio", "torque_joint", "body_depth", "body_pair",
           "arms_depth", "arms_pair", "limit_margin", "out_of_limits", "rest_error", "range",
           "track_max", "track_rms", "saturation", "vibration"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=ROOT / "data/kimodo_g1")
    ap.add_argument("--catalog", default=ROOT / "gestures.yaml")
    ap.add_argument("--robots", nargs="+", default=list(robots.ROBOTS))
    ap.add_argument("--menagerie", help="MuJoCo Menagerie checkout (or set MENAGERIE_DIR)")
    ap.add_argument("--only", help="only gestures whose id contains this text")
    ap.add_argument("--out", default=ROOT / "results")
    ap.add_argument("--always-b", action="store_true", help="run the closed-loop level even when level A fails")
    args = ap.parse_args()

    kinds = {g["id"]: g["kind"] for g in yaml.safe_load(Path(args.catalog).read_text())["gestures"]}
    rest_src, cands = motion.load_gestures(args.data)
    if args.only:
        cands = [c for c in cands if args.only in c.gesture]
    out = Path(args.out)
    (out / "accepted").mkdir(parents=True, exist_ok=True)
    src = robots.load("unitree_g1", args.menagerie)
    rows, summary = [], {"thresholds": THRESHOLDS, "robots": {}}

    for name in args.robots:
        t0 = time.time()
        robot = robots.load(name, args.menagerie)
        rest = retarget.retarget(src, robot, rest_src[None])[0][0]
        filt = Filter(robot, rest, always_b=args.always_b)
        best = {}
        reasons = Counter()
        for c in cands:
            q, rinfo = retarget.retarget(src, robot, c.arms, rest)
            q, pinfo = motion.prepare(q, rest, c.fps)
            res = filt(q, kinds.get(c.gesture, "once"), rinfo)
            m = res["metrics"]
            fails = res["fails_a"] + res["fails_b"]
            reasons.update(fails)
            rows.append({"robot": name, "gesture": c.gesture, "candidate": c.index, "passed": res["passed"],
                         "fails": " ".join(fails), **pinfo, **{k: m.get(k, "") for k in COLUMNS if k in m}})
            if res["passed"] and (c.gesture not in best or m["jerk_p99"] < best[c.gesture][2]["jerk_p99"]):
                best[c.gesture] = (c, q, m, pinfo)
        folder = out / "accepted" / name
        folder.mkdir(parents=True, exist_ok=True)
        for f in folder.glob("*.npz"):
            f.unlink()
        for g, (c, q, m, pinfo) in sorted(best.items()):
            np.savez(folder / f"{g}.npz", q=q.astype(np.float32), rate=motion.RATE,
                     joints=np.array(robot.arm_joints), candidate=c.index, prompt=c.prompt,
                     metrics=json.dumps({k: v for k, v in m.items()}), **{k: v for k, v in pinfo.items()})
        mine = [r for r in rows if r["robot"] == name]
        gestures = sorted({c.gesture for c in cands})
        summary["robots"][name] = {
            "label": robot.spec.label, "arm_dof": robot.spec.arm_dof,
            "gestures": len(gestures), "gestures_kept": len(best),
            "kept": sorted(best), "lost": [g for g in gestures if g not in best],
            "candidates": len(mine), "candidates_passed": sum(r["passed"] for r in mine),
            "failures": dict(reasons.most_common()),
            "seconds": round(time.time() - t0, 1),
        }
        s = summary["robots"][name]
        print(f"{name:18s} {s['gestures_kept']:2d}/{s['gestures']} gestures kept, "
              f"{s['candidates_passed']}/{s['candidates']} candidates pass, {s['seconds']} s; "
              f"failures {s['failures']}", flush=True)

    with open(out / "candidates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in COLUMNS})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
