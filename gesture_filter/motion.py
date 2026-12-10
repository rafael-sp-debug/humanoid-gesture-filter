"""Load Kimodo output and prepare a joint trajectory the way a robot would play it.

Preparation, in order (each step is reported, nothing is hidden from the checks):
  1. anchor: blend the first and last 0.3 s into the rest pose with a minimum-jerk weight, so every gesture starts
     and ends exactly where the robot is waiting (Kimodo is pinned to it, but only approximately);
  2. resample from Kimodo's 30 fps to the 50 Hz control rate and smooth with a 40 ms Gaussian;
  3. slow down: if the fastest joint goes over the speed cap, stretch time (up to 2x) instead of cutting the motion.
Joint limits are not clamped here: a trajectory that leaves the range fails the limits check, it is not repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

KIMODO_ARMS = slice(7 + 15, 7 + 29)   # G1 qpos: 7 floating base + 29 joints; arms are joints 15..28
RATE = 50.0                           # Hz, control rate the checks run at
ANCHOR_S = 0.3
SMOOTH_S = 0.04
SPEED_CAP = 2.5                       # rad/s; above this the gesture is played slower
MAX_STRETCH = 2.0


@dataclass
class Candidate:
    gesture: str
    index: int
    prompt: str
    fps: float
    arms: np.ndarray                  # (T, 14) G1 arm angles


def load_gestures(folder: str | Path):
    """Kimodo files written by scripts/generate_kimodo.py → (rest arms (14,), [Candidate])."""
    folder = Path(folder)
    rest = np.load(folder / "rest.npz")["qpos"][KIMODO_ARMS].astype(float)
    cands = []
    for f in sorted(folder.glob("*.npz")):
        if f.name == "rest.npz":
            continue
        z = np.load(f)
        for i, qpos in enumerate(z["qpos"]):
            cands.append(Candidate(f.stem, i, str(z["prompt"]), float(z["fps"]), qpos[:, KIMODO_ARMS].astype(float)))
    return rest, cands


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def anchor(q, rest, fps, seconds=ANCHOR_S):
    """Blend both ends into the rest pose."""
    q = q.copy()
    n = max(2, int(round(seconds * fps)))
    n = min(n, len(q) // 2)
    w = min_jerk(np.arange(n) / (n - 1))[:, None]          # 0 at the end frame → 1 inside
    q[:n] = rest + w * (q[:n] - rest)
    q[-n:] = rest + w[::-1] * (q[-n:] - rest)
    return q


def resample(q, fps_in, rate=RATE, stretch=1.0):
    t_in = np.arange(len(q)) / fps_in * stretch
    t = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / rate)
    return np.stack([np.interp(t, t_in, q[:, k]) for k in range(q.shape[1])], axis=1)


def smooth(q, rate=RATE, sigma_s=SMOOTH_S):
    sigma = sigma_s * rate
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(q, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(q.shape[1])], axis=1)


def derivatives(q, rate=RATE):
    v = np.gradient(q, 1.0 / rate, axis=0)
    a = np.gradient(v, 1.0 / rate, axis=0)
    j = np.gradient(a, 1.0 / rate, axis=0)
    return v, a, j


def prepare(q, rest, fps, speed_cap=SPEED_CAP, max_stretch=MAX_STRETCH):
    """Kimodo-rate joint trajectory of one robot → (50 Hz trajectory, info)."""
    q = anchor(q, rest, fps)
    out = smooth(resample(q, fps))
    v_max = float(np.abs(derivatives(out)[0]).max())
    stretch = 1.0
    if v_max > speed_cap:
        stretch = min(max_stretch, v_max / speed_cap * 1.02)
        out = smooth(resample(q, fps, stretch=stretch))
    out = anchor(out, rest, RATE, seconds=0.1)              # smoothing pulls the ends: put them back exactly
    return out, {"slowed_by": round(stretch, 2), "seconds": round((len(out) - 1) / RATE, 2)}
