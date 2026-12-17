"""A reproducible, static text layout and timed test in stimulus pixels."""
from dataclasses import asdict
import random
import math
import string

DEFAULT = "THE OWL|FLIES AT|DUSK"
W, H = 1200, 720


def layout(text):
    lines = [s.strip() for s in text.split("|")]
    if (not 1 <= len(lines) <= 3 or any(not 1 <= len(s) <= 24 for s in lines)
            or any(c not in string.ascii_letters+" " for line in lines for c in line)):
        raise ValueError("Use 1 to 3 lines of 1 to 24 English letters/spaces. Separate lines with |.")
    dx = min(140, round(0.84*W/max(map(len, lines))))
    dy = 168
    cells = []
    for row, line in enumerate(lines):
        for col, letter in enumerate(line):
            if letter == " ":
                continue
            cells.append(dict(id=len(cells), row=row, col=col, letter=letter,
                              x=round((W-dx*(len(line)-1))/2 + col*dx),
                              y=round((H-dy*(len(lines)-1))/2 + row*dy)))
    if len(cells) < 3:
        raise ValueError("Use at least three letters.")
    return dict(width=W, height=H, dx=dx, dy=dy, lines=lines, cells=cells)


def make_plan(text=DEFAULT, seconds=10, seed=17):
    if not 1 <= seconds <= 300:
        raise ValueError("Choose a reading duration from 1 to 300 seconds.")
    page = layout(text)
    seq = []

    def segment(phase, duration, xy=None, target=None, settle=0):
        start = seq[-1]["end_ms"] if seq else 0
        s = dict(phase=phase, start_ms=start, end_ms=start+duration, settle_ms=settle)
        if xy is not None:
            s.update(x=xy[0], y=xy[1])
        if target is not None:
            s.update(target=target)
        seq.append(s)

    center = (W//2, H//2)
    segment("ready", 2000)
    for i in [4, 0, 8, 2, 6, 1, 7, 3, 5]:
        segment("fit", 1250, ([95, 600, 1105][i%3], [110, 360, 610][i//3]), settle=600)
    for xy in [(220, 200), (954, 490), (465, 390), (743, 205),
               (215, 503), (960, 315), (475, 534), (731, 357)]:
        segment("check", 1000, xy, settle=650)
    segment("instructions", 2350)
    rng = random.Random(seed)
    # Use different letters at identical locations so the reader cannot
    # preview the free reading passage during the accuracy check.
    scrambled = "".join(rng.choice(string.ascii_uppercase) for _ in page["cells"])
    order = list(range(len(scrambled)))
    rng.shuffle(order)
    for i in (order*4)[:12]:
        c = page["cells"][i]
        segment("cue", 1050, (c["x"], c["y"]), i, 700)
    segment("prepare", 2400)
    segment("read", round(seconds*1000))
    segment("finish", 1350)
    for xy in [center, (235, 220), (965, 500)]:
        segment("drift", 1150, xy, settle=800)
    return dict(text=text, cues=scrambled, segments=seq)


def validate(plan):
    page = layout(plan["text"])
    end = 0
    for s in plan["segments"]:
        if s["phase"] not in {"fit", "check", "cue", "read", "drift",
                              "instructions", "prepare", "finish", "ready"}:
            raise ValueError(f"Unknown phase {s['phase']}")
        start, stop = s["start_ms"], s["end_ms"]
        if not (end <= start < stop and 0 <= s.get("settle_ms", 0) < stop-start
                and math.isfinite(stop)):
            raise ValueError("Segments must be finite, ordered, nonoverlapping and in milliseconds.")
        end = stop
        if s["phase"] in ("fit", "check", "drift", "cue"):
            if not (0 <= s["x"] <= W and 0 <= s["y"] <= H):
                raise ValueError("Target outside the stimulus.")
        if s["phase"] == "cue":
            if s["target"] not in range(len(page["cells"])):
                raise ValueError("Cue index outside the layout.")
            c = page["cells"][s["target"]]
            if (c["x"], c["y"]) != (s["x"], s["y"]):
                raise ValueError("Cue and target positions differ.")
    if sum(s["phase"] == "read" for s in plan["segments"]) != 1:
        raise ValueError("A test needs one free reading segment.")
    return page


def at(plan, t):
    for k, s in enumerate(plan["segments"]):
        if s["start_ms"] <= t < s["end_ms"]:
            return k, s
    return -1, dict(phase="outside", start_ms=0)


def observation(t, eye, plan=None):
    # Classify the same timestamp that goes to CSV. Container timestamps can
    # be a few floating-point units below an exact trial or settling boundary.
    t = round(t, 4)
    k, s = at(plan, t) if plan else (-1, {"phase":"unmapped", "start_ms":0})
    return dict(ms=t, phase=s["phase"], trial=k,
                settled=t-s["start_ms"] >= s.get("settle_ms", 0),
                **asdict(eye), x=None, y=None)
