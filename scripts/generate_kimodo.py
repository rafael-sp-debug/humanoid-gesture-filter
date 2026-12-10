#!/usr/bin/env python3
"""Generate gesture candidates with Kimodo on the Unitree G1 skeleton.

Runs where Kimodo runs (a CUDA GPU with ~17 GB free, or ~3 GB with TEXT_ENCODER_DEVICE=cpu). Everything after this
step (retargeting, filtering, rendering) runs on a CPU with MuJoCo only.

  python scripts/generate_kimodo.py --catalog gestures.yaml --out data/kimodo_g1 --samples 4

Writes one file per gesture, data/kimodo_g1/<id>.npz:
  qpos   (samples, frames, 36) float32, MuJoCo qpos of the G1 at 30 fps (7 floating base + 29 joints)
  fps, prompt, seed, steps, model
and data/kimodo_g1/rest.npz with the rest pose every gesture starts and ends in.

Resumable: a gesture whose file already exists is skipped.
"""

import argparse
import json
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import yaml
from kimodo import load_model
from kimodo.constraints import FullBodyConstraintSet
from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.tools import seed_everything

MODEL = "Kimodo-G1-RP-v1"
REST_PROMPT = "A person stands still and upright with both arms relaxed at the sides."


def rest_pose(model, conv, device, steps):
    """Kimodo's own idle pose: the middle frame of a 'standing still' clip, moved to the origin, facing +x."""
    seed_everything(0)
    n = int(4.0 * model.fps)
    out = model([REST_PROMPT], [n], constraint_lst=[], num_denoising_steps=steps, num_samples=1,
                multi_prompt=True, post_processing=False, return_numpy=True)
    qpos = np.asarray(conv.dict_to_qpos(out, device), dtype=np.float64).reshape(n, -1)
    rest = qpos[n // 2].copy()
    rest[0:2] = 0.0
    rest[3:7] = [1.0, 0.0, 0.0, 0.0]
    rest[7 + 12:7 + 15] = 0.0                       # waist straight: the filter keeps it fixed
    return rest


def pin_to_rest(conv, skeleton, rest, n, fps, device):
    """Full-body keyframe constraint: first and last frame equal the rest pose."""
    # convert a whole clip: the root-trajectory helper needs more than two frames
    qpos = torch.tensor(np.repeat(rest[None], n, axis=0), dtype=torch.float32, device=device)
    m = conv.qpos_to_motion_dict(qpos, fps)
    idx = torch.tensor([0, n - 1], device=device)
    return FullBodyConstraintSet(skeleton, idx, m["posed_joints"][idx], m["global_rot_mats"][idx])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", default="gestures.yaml")
    ap.add_argument("--out", default="data/kimodo_g1")
    ap.add_argument("--samples", type=int, default=4, help="candidates per gesture")
    ap.add_argument("--steps", type=int, default=100, help="diffusion steps")
    ap.add_argument("--only", help="only gestures whose id contains this text")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gestures = yaml.safe_load(Path(args.catalog).read_text())["gestures"]
    if args.only:
        gestures = [g for g in gestures if args.only in g["id"]]
    todo = [g for g in gestures if not (out / f"{g['id']}.npz").exists()]
    print(f"{len(gestures)} gestures, {len(todo)} to generate, {args.samples} candidates each", flush=True)
    if not todo:
        return

    device = "cuda:0"
    t0 = time.time()
    model = load_model(MODEL, device=device, default_family="Kimodo")
    conv = MujocoQposConverter(model.skeleton)
    fps = int(model.fps)
    print(f"model loaded in {time.time() - t0:.1f} s", flush=True)
    try:
        commit = subprocess.run(["git", "-C", str(Path(__import__("kimodo").__file__).parents[1]), "rev-parse",
                                 "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""

    rest_file = out / "rest.npz"
    if rest_file.exists():
        rest = np.load(rest_file)["qpos"]
    else:
        rest = rest_pose(model, conv, device, args.steps)
        np.savez(rest_file, qpos=rest, prompt=REST_PROMPT, model=MODEL)

    timings = []
    for k, g in enumerate(todo, 1):
        n = int(round(g["seconds"] * fps))
        seed = zlib.crc32(g["id"].encode()) % 2**31
        seed_everything(seed)
        torch.cuda.synchronize()
        t = time.time()
        res = model([g["prompt"]], [n], constraint_lst=[pin_to_rest(conv, model.skeleton, rest, n, fps, device)],
                    num_denoising_steps=args.steps, num_samples=args.samples, multi_prompt=True,
                    post_processing=False, return_numpy=True)
        qpos = np.asarray(conv.dict_to_qpos(res, device), dtype=np.float32).reshape(args.samples, n, -1)
        torch.cuda.synchronize()
        dt = time.time() - t
        timings.append(dt)
        if not np.all(np.isfinite(qpos)):
            print(f"{g['id']}: non-finite output, skipped", flush=True)
            continue
        np.savez_compressed(out / f"{g['id']}.npz", qpos=qpos, fps=fps, prompt=g["prompt"], seed=seed,
                            steps=args.steps, model=MODEL, kimodo_commit=commit)
        print(f"[{k}/{len(todo)}] {g['id']}: {args.samples} x {g['seconds']} s in {dt:.1f} s", flush=True)

    stats = {"model": MODEL, "kimodo_commit": commit, "samples_per_call": args.samples, "steps": args.steps,
             "seconds_per_call": [round(x, 2) for x in timings],
             "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
             "gpu": torch.cuda.get_device_name(0)}
    (out / "generation_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
