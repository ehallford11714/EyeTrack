"""Generate a deterministic camera test signal, never used as human results."""
import math
import cv2
import numpy as np
from protocol import at, make_plan, layout


def generate(path, degraded=False, fps=30):
    sequence = [1, 4, 5, 3, 6, 9, 11, 14, 16]
    dwell = [300, 235, 200, 365, 300, 265, 335, 300, 400]
    ends = np.cumsum(dwell)
    plan = make_plan(seconds=ends[-1]/1000)
    cells = layout(plan["text"])["cells"]
    plan["synthetic"] = True
    plan["truth"] = sequence
    # Optical bench surrogate: a dark disc and annulus move in a fixed field.
    rng = np.random.default_rng(29)
    size = (200, 128)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write an MJPEG test video.")
    try:
        for frame in range(math.ceil(plan["segments"][-1]["end_ms"]*fps/1000)):
            t = 1000*frame/fps
            _, s = at(plan, t)
            x, y = s.get("x", 600), s.get("y", 360)
            blank = False
            if s["phase"] == "read":
                elapsed = t - s["start_ms"]
                i = int(np.searchsorted(ends, elapsed, side="right"))
                c = cells[sequence[i]]
                x, y = c["x"], c["y"]
                if 1400 < elapsed < 1500:
                    blank = True
                if i and elapsed-ends[i-1] < 32:
                    prev = cells[sequence[i-1]]
                    f = (elapsed-ends[i-1])/32
                    x, y = prev["x"]*(1-f)+x*f, prev["y"]*(1-f)+y*f
            if degraded and s["phase"] in ("check", "cue", "read", "drift"):
                x += 115
            px = int(round(100 + .099*(x-600) + .009*(y-360) + rng.normal(0, .58)))
            py = int(round(64 + .009*(x-600) + .092*(y-360) + rng.normal(0, .48)))
            img = np.full((size[1], size[0], 3), 209, np.uint8)
            if not blank:
                cv2.circle(img, (px, py), 23, (134,)*3, -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 12, (15,)*3, -1, cv2.LINE_AA)
                cv2.circle(img, (px-4, py-5), 2, (240,)*3, -1)
            writer.write(img)
    finally:
        writer.release()
    return plan
