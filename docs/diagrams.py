"""Generate the README diagrams and charts as standalone SVG files (no dependencies beyond the standard library).

    python docs/diagrams.py            # reads results/summary.json and results/candidates.csv
"""

import json
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent / "results"

INK, MUTED, LINE = "#1f2937", "#6b7280", "#9ca3af"
PALETTE = {
    "io": ("#f9fafb", "#6b7280"),     # files
    "gen": ("#f5f3ff", "#7c3aed"),    # generation on the GPU
    "geo": ("#f0f9ff", "#0284c7"),    # retargeting and preparation
    "chk": ("#fff7ed", "#ea580c"),    # physics checks
    "ok": ("#ecfdf5", "#059669"),     # kept
    "bad": ("#fef2f2", "#dc2626"),    # rejected
}
FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"
MONO = "font-family='JetBrains Mono, Consolas, Menlo, monospace'"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical, fixed order
SEQ = ["#eef4fc", "#cfe0f6", "#a6c6ee", "#73a5e3", "#257de0", "#1a5aa6"]   # one hue, light → dark
GRID = "#eeeeee"

ROBOT_ORDER = ["unitree_g1", "unitree_h1", "booster_t1", "apptronik_apollo"]
PLAIN = {
    "speed": "Too fast (joint speed)", "acceleration": "Jerky start / stop (acceleration)",
    "jerk": "Jerky (jerk)", "arms_collide": "Arms collide", "hits_body": "Hand hits the body",
    "joint_limits": "Leaves the joint range", "torque": "Needs too much torque",
    "cannot_reach": "Cannot reach the pose", "tracking": "Motors cannot keep up (sim)",
    "saturates": "Motors saturate (sim)", "vibrates": "Shakes (sim)", "not_at_rest": "Does not end at rest",
    "too_small": "Barely moves",
}


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.parts.append(f"<rect width='{w}' height='{h}' rx='14' fill='#ffffff'/>")
        self.text(24, 36, title, size=18, weight=700)

    def text(self, x, y, s, size=13, color=INK, weight=400, anchor="start", mono=False):
        self.parts.append(
            f"<text x='{x}' y='{y}' {MONO if mono else FONT} font-size='{size}' font-weight='{weight}' "
            f"fill='{color}' text-anchor='{anchor}'>{escape(s)}</text>")

    def box(self, x, y, w, h, title, lines=(), kind="io", dashed=False, num=None):
        fill, stroke = PALETTE[kind]
        dash = " stroke-dasharray='6 4'" if dashed else ""
        self.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='10' fill='{fill}' "
                          f"stroke='{stroke}' stroke-width='1.6'{dash}/>")
        self.parts.append(f"<rect x='{x}' y='{y}' width='6' height='{h}' rx='3' fill='{stroke}'/>")
        tx = x + 18
        if num is not None:
            self.parts.append(f"<circle cx='{x + 30}' cy='{y + 19}' r='11' fill='{stroke}'/>")
            self.text(x + 30, y + 23.5, str(num), size=12, color="#ffffff", weight=700, anchor="middle")
            tx = x + 48
        self.text(tx, y + 24, title, size=14, weight=700)
        for i, line in enumerate(lines):
            self.text(x + 18, y + 46 + i * 18, line, size=12, color=MUTED)

    def legend(self, x, y, items, title="Colour key:"):
        self.text(x, y + 4, title, size=12, weight=700)
        x += 8 * len(title) + 8
        x_start = x
        for kind, label in items:
            if x + 26 + 6.6 * len(label) > self.w - 16:
                x, y = x_start, y + 26
            if kind == "dashed":
                self.parts.append(f"<rect x='{x}' y='{y - 9}' width='18' height='16' rx='4' fill='#ffffff' "
                                  f"stroke='{MUTED}' stroke-width='1.6' stroke-dasharray='4 3'/>")
            else:
                fill, stroke = PALETTE[kind]
                self.parts.append(f"<rect x='{x}' y='{y - 9}' width='18' height='16' rx='4' fill='{fill}' "
                                  f"stroke='{stroke}' stroke-width='1.6'/>")
                self.parts.append(f"<rect x='{x}' y='{y - 9}' width='5' height='16' rx='2' fill='{stroke}'/>")
            self.text(x + 26, y + 4, label, size=12)
            x += 26 + 6.6 * len(label) + 22

    def arrow(self, pts, label=None, color=LINE, lx=None, ly=None, dashed=False, width=1.8, marker="ah"):
        d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
        dash = " stroke-dasharray='5 4'" if dashed else ""
        self.parts.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{width}'{dash}"
                          f" marker-end='url(#{marker})'/>")
        if label:
            if lx is None:
                (x1, y1), (x2, y2) = pts[len(pts) // 2 - 1], pts[len(pts) // 2]
                lx, ly = (x1 + x2) / 2, (y1 + y2) / 2
            width = 6.6 * len(label) + 14
            self.parts.append(f"<rect x='{lx - width / 2}' y='{ly - 11}' width='{width}' height='20' rx='5' "
                              f"fill='#ffffff' stroke='#e5e7eb'/>")
            self.text(lx, ly + 4, label, size=11, color=INK, anchor="middle")

    def save(self, name):
        defs = ("<defs>"
                "<marker id='ah' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
                f"orient='auto-start-reverse'><path d='M0 0 L10 5 L0 10 z' fill='{LINE}'/></marker>"
                + "".join(f"<marker id='a{i}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6' markerHeight='6' "
                          f"orient='auto'><path d='M0 0 L10 5 L0 10 z' fill='{c}'/></marker>"
                          for i, c in enumerate(SERIES)) + "</defs>")
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
               f"viewBox='0 0 {self.w} {self.h}'>{defs}{''.join(self.parts)}</svg>\n")
        (OUT / name).write_text(svg, encoding="utf-8")
        print("wrote", OUT / name)


# --------------------------------------------------------------------------------------------------- diagrams
def architecture():
    s = Svg(1060, 600, "From a text prompt to gestures each robot can physically play")
    s.text(24, 60, "Read left to right. Step 1 runs once on a GPU; steps 2 to 5 run on a CPU, once per robot.",
           size=13, color=MUTED)
    y = 90
    s.box(20, y, 200, 96, "Gesture catalogue", ["gestures.yaml", "16 text prompts", "(wave, point, welcome...)"], "io")
    s.box(260, y, 300, 96, "Kimodo text-to-motion", ["diffusion model, Unitree G1 skeleton",
                                                     "4 candidates per prompt, 30 fps",
                                                     "first and last frame pinned to rest"], "gen", num=1)
    s.box(600, y, 210, 96, "Candidates", ["data/kimodo_g1/*.npz", "64 clips of G1 joint angles"], "io")
    s.arrow([(220, 138), (258, 138)])
    s.arrow([(560, 138), (598, 138)])
    # per-robot pipeline
    y2 = 250
    s.parts.append(f"<rect x='14' y='{y2 - 24}' width='1032' height='168' rx='12' fill='none' stroke='#d1d5db' "
                   "stroke-dasharray='6 4'/>")
    s.text(28, y2 + 140, "For each robot: Unitree G1, Unitree H1, Booster T1, Apptronik Apollo (MuJoCo Menagerie)",
           size=12, color=MUTED, weight=600)
    s.box(28, y2 + 6, 190, 118, "Retarget", ["G1: angles copied", "others: match arm", "directions with IK"], "geo", num=2)
    s.box(238, y2 + 6, 190, 118, "Prepare", ["blend ends into rest", "resample to 50 Hz, smooth",
                                             "slow down up to 2x"], "geo", num=3)
    s.box(448, y2 + 6, 200, 118, "Level A checks", ["limits, speed, jerk", "torque (inverse dynamics)",
                                                    "self-collision, reach"], "chk", num=4)
    s.box(668, y2 + 6, 200, 118, "Level B checks", ["simulate the motors at 1 kHz",
                                                    "PD + gravity, torque limits", "lag, saturation, shaking"],
          "chk", num=5)
    s.arrow([(705, 186), (705, 214), (123, 214), (123, y2 + 4)], "every candidate", lx=420, ly=214)
    s.arrow([(218, y2 + 65), (236, y2 + 65)])
    s.arrow([(428, y2 + 65), (446, y2 + 65)])
    s.arrow([(648, y2 + 65), (666, y2 + 65)])
    s.box(888, y2 + 6, 150, 54, "Kept", ["best per gesture"], "ok")
    s.box(888, y2 + 70, 150, 54, "Rejected", ["with the reasons"], "bad")
    s.arrow([(868, y2 + 40), (886, y2 + 33)])
    s.arrow([(868, y2 + 90), (886, y2 + 97)])
    # outputs
    y3 = 432
    s.box(600, y3, 438, 70, "results/", ["candidates.csv (every metric), summary.json,",
                                         "accepted/<robot>/<gesture>.npz (50 Hz joint angles)"], "io")
    s.arrow([(963, y2 + 126), (963, y3 - 2)])
    s.legend(20, y3 + 100, [("io", "files"), ("gen", "generation (GPU)"), ("geo", "retarget / prepare"),
                           ("chk", "physics checks (MuJoCo)"), ("ok", "kept"), ("bad", "rejected"),
                           ("dashed", "repeated per robot")])
    s.text(20, 584, "Level B runs on every candidate in the published results (--always-b) so the report has all metrics; "
           "by default it is skipped once level A fails.", size=12, color=MUTED)
    s.save("architecture.svg")


# ---------------------------------------------------------------------------------------------------- charts
def _bar(s, x, y, w, h, color, round_end=True):
    if w <= 0:
        return
    r = min(4, w) if round_end else 0
    s.parts.append(f"<path d='M{x} {y} H{x + w - r} Q{x + w} {y} {x + w} {y + r} V{y + h - r} "
                   f"Q{x + w} {y + h} {x + w - r} {y + h} H{x} Z' fill='{color}'/>")


def _key(s, x, y, items):
    for label, color in items:
        s.parts.append(f"<rect x='{x}' y='{y - 10}' width='12' height='12' rx='3' fill='{color}'/>")
        s.text(x + 18, y, label, size=12, color=INK)
        x += 34 + 6.8 * len(label)


def kept_chart(summary):
    rob = summary["robots"]
    names = [n for n in ROBOT_ORDER if n in rob]
    w, left, top, bar_h, gap = 1000, 230, 96, 22, 26
    scale = w - left - 120
    bottom = top + len(names) * (2 * bar_h + 4 + gap) - gap
    s = Svg(w, bottom + 76, "How much of the Kimodo output each robot can play")
    _key(s, 24, 66, [("Gestures kept (at least 1 of 4 candidates passes)", SERIES[0]),
                     ("Candidates that pass", SERIES[1])])
    for t in (0, 25, 50, 75, 100):
        x = left + t / 100 * scale
        s.parts.append(f"<line x1='{x}' y1='{top - 8}' x2='{x}' y2='{bottom}' stroke='{GRID}'/>")
        s.text(x, bottom + 16, f"{t} %", size=11, color=MUTED, anchor="middle")
    for i, n in enumerate(names):
        r = rob[n]
        y = top + i * (2 * bar_h + 4 + gap)
        s.text(left - 14, y + 16, r["label"], size=13, anchor="end", weight=600)
        s.text(left - 14, y + 34, f"{r['arm_dof']}-DoF arms", size=11, anchor="end", color=MUTED)
        for k, (v, n_all, color) in enumerate([(r["gestures_kept"], r["gestures"], SERIES[0]),
                                               (r["candidates_passed"], r["candidates"], SERIES[1])]):
            yy = y + k * (bar_h + 4)
            _bar(s, left, yy, v / n_all * scale, bar_h, color)
            s.text(left + v / n_all * scale + 8, yy + 16, f"{v}/{n_all}", size=12, weight=700)
    s.text(24, bottom + 44, "Same 64 Kimodo clips for every robot (16 prompts x 4 candidates). Robots from MuJoCo "
           "Menagerie; thresholds in gesture_filter/checks.py.", size=11, color=MUTED)
    s.text(24, bottom + 60, "Apollo's low numbers come from its model's heavy arm-joint damping (17 to 35 N·m·s/rad) and "
           "its narrow shoulder rotation (±27°); see Results.", size=11, color=MUTED)
    s.save("kept.svg")


def failures_chart(summary):
    """Heat table: how many of the 64 candidates fail each check, per robot."""
    rob = summary["robots"]
    names = [n for n in ROBOT_ORDER if n in rob]
    checks = sorted({c for n in names for c in rob[n]["failures"]},
                    key=lambda c: -sum(rob[n]["failures"].get(c, 0) for n in names))
    w, left, top, cw, ch = 1000, 300, 110, 150, 30
    s = Svg(w, top + len(checks) * ch + 92, "Why candidates were rejected (number of the 64 that fail each check)")
    s.text(24, 60, "A candidate can fail several checks, so a column adds up to more than its rejections. "
           "Darker = more candidates.", size=13, color=MUTED)
    for j, n in enumerate(names):
        s.text(left + j * cw + cw / 2, top - 12, rob[n]["label"], size=13, weight=600, anchor="middle")
    for i, c in enumerate(checks):
        y = top + i * ch
        s.text(left - 14, y + 20, PLAIN.get(c, c), size=13, anchor="end")
        for j, n in enumerate(names):
            v = rob[n]["failures"].get(c, 0)
            k = 0 if v == 0 else min(len(SEQ) - 1, 1 + (v - 1) // 10)
            s.parts.append(f"<rect x='{left + j * cw + 2}' y='{y + 2}' width='{cw - 4}' height='{ch - 4}' rx='4' "
                           f"fill='{SEQ[k]}'/>")
            s.text(left + j * cw + cw / 2, y + 20, str(v) if v else "–", size=12, weight=700 if v else 400,
                   anchor="middle", color="#ffffff" if k >= 4 else (INK if v else MUTED))
    yk = top + len(checks) * ch + 30
    s.text(24, yk + 4, "Colour key:", size=12, weight=700)
    for i, (lab, col) in enumerate([("0", SEQ[0]), ("1-10", SEQ[1]), ("11-20", SEQ[2]), ("21-30", SEQ[3]),
                                    ("31-40", SEQ[4]), ("41+", SEQ[5])]):
        s.parts.append(f"<rect x='{120 + i * 80}' y='{yk - 9}' width='22' height='16' rx='3' fill='{col}'/>")
        s.text(148 + i * 80, yk + 4, lab, size=12)
    s.text(24, yk + 34, "\"(sim)\" rows come from level B, the simulated motors; the rest from level A. Level B ran on "
           "every candidate here (--always-b).", size=11, color=MUTED)
    s.save("failures.svg")


def main():
    architecture()
    summary = json.loads((RESULTS / "summary.json").read_text())
    kept_chart(summary)
    failures_chart(summary)


if __name__ == "__main__":
    main()
