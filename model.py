"""Dispersion-based fixation events and a weak, causal reading-order model."""
from collections import defaultdict, Counter
import math
import numpy as np
from protocol import validate


def rate(rows):
    if len(rows) < 2:
        return 0.0
    return round(1000*(len(rows)-1)/max(0.001, rows[-1]["ms"]-rows[0]["ms"]), 2)


def fraction(rows):
    return sum(s["status"] == "ok" for s in rows) / max(1, len(rows))


def fit(plan, trials):
    eyes, dots, poses = [], [], []
    for i, s in enumerate(plan["segments"]):
        if s["phase"] != "fit":
            continue
        group = trials[i]
        good = [r for r in group if r["status"] == "ok"]
        if len(good) < 4 or fraction(group) < .6:
            continue
        eyes.append(np.median([[r["u"], r["v"]] for r in good], axis=0))
        dots.append([s["x"], s["y"]])
        poses.extend((r["cx"], r["cy"], r["width"]) for r in good if r["width"])
    if len(eyes) < 7:
        raise ValueError(f"Only {len(eyes)}/9 usable calibration dots. Need at least seven. "
                         "Check lighting, framing and whether both eyes are open.")
    matrix = np.column_stack([eyes, np.ones(len(eyes))])
    if (np.linalg.matrix_rank(matrix) < 3 or np.linalg.cond(matrix) > 1e4
            or np.linalg.matrix_rank(np.column_stack([dots, np.ones(len(dots))])) < 3):
        raise ValueError("Degenerate calibration. Follow all nine dots with a steady head.")
    beta = np.linalg.lstsq(matrix, dots, rcond=None)[0]
    if np.linalg.matrix_rank(beta[:2]) < 2:
        raise ValueError("No two-dimensional gaze signal. Recalibrate.")
    return beta, np.median(poses, axis=0) if poses else None, len(eyes)


def apply_mapping(rows, beta, pose):
    for r in rows:
        if r["status"] != "ok":
            continue
        if pose is not None and (abs(r["cx"]-pose[0]) > .045 or
                                 abs(r["cy"]-pose[1]) > .055 or
                                 abs(r["width"]/pose[2]-1) > .14):
            r["status"] = "head_moved"
            continue
        xy = [r["u"], r["v"], 1] @ beta
        r["x"], r["y"] = map(float, xy)


def check_targets(plan, page, trials):
    results = []
    for i, s in enumerate(plan["segments"]):
        if s["phase"] not in ("check", "drift", "cue"):
            continue
        group = trials[i]
        good = [r for r in group if r["status"] == "ok"]
        record = dict(phase=s["phase"], trial=i, target=s.get("target"),
                      x=s["x"], y=s["y"], n=len(good), predicted_x=None, predicted_y=None,
                      err_x=None, err_y=None, hit=False)
        if (len(good) >= 3 and fraction(group) >= .6
                and good[-1]["ms"]-good[0]["ms"] >= 100):
            xy = np.median([[r["x"], r["y"]] for r in good], axis=0)
            ex, ey = xy - [s["x"], s["y"]]
            record.update(predicted_x=float(xy[0]), predicted_y=float(xy[1]),
                          err_x=float(ex), err_y=float(ey),
                          hit=bool(abs(ex) < page["dx"]/2 and abs(ey) < page["dy"]/2))
        results.append(record)
    return results


def quality(page, targets, read, duration):
    checks = [s for s in targets if s["phase"] == "check" and s["n"] and s["err_x"] is not None]
    cues = [s for s in targets if s["phase"] == "cue"]
    drift = [s for s in targets if s["phase"] == "drift"]
    errors = np.abs([[s["err_x"], s["err_y"]] for s in checks])
    pitch = np.array([page["dx"], page["dy"]])
    p90 = np.percentile(errors, 90, axis=0) if len(checks) else None
    reasons = []
    if len(checks) < 6 or len({(c["x"], c["y"]) for c in checks}) < 6:
        reasons.append("Need six distinct validation dots")
    if p90 is None or np.any(p90 >= pitch/2):
        reasons.append("Validation error exceeds half a cell")
    if len({c["target"] for c in cues}) < min(6, len(page["cells"])) or len(cues) < 10:
        reasons.append("Too few independent letter prompts")
    hits = sum(c["hit"] for c in cues)
    if hits < .8*len(cues):
        reasons.append("Fewer than 80% of prompts landed in the correct cell")
    if len(drift) < 3 or not all(c["hit"] for c in drift):
        reasons.append("End-of-test drift check missing or failed")
    if fraction(read) < .75:
        reasons.append("Fewer than 75% usable reading frames")
    if rate(read) < 20:
        reasons.append("Fewer than 20 processed frames per second")
    if not read or (read[-1]["ms"] - read[0]["ms"]) < duration*.9:
        reasons.append("Incomplete reading interval")
    return dict(p90_px=p90.tolist() if p90 is not None else None,
                p90_cells=(p90/pitch).tolist() if p90 is not None else None,
                checks=len(checks), cue_hits=hits, cue_total=len(cues),
                drift_hits=sum(c["hit"] for c in drift), drift_total=len(drift),
                read_fps=rate(read), valid_fraction=fraction(read), reasons=reasons,
                rejected=dict(Counter(r["status"] for r in read if r["status"] != "ok")))


def fixations(read, pitch, min_ms=100, spread=.78):
    """I-DT variant. Use an axis-aligned box, median center and hard breaks."""
    events = []
    block = []
    run = 0

    def flush():
        if len(block) < 3:
            return
        points = np.array([[r["x"], r["y"]] for r in block])
        t = [r["ms"] for r in block]
        a = 0
        while a < len(t)-2:
            lo = hi = points[a]
            b = a+1
            while b < len(t):
                lo, hi = np.minimum(lo, points[b]), np.maximum(hi, points[b])
                if np.any(hi-lo > spread*pitch):
                    break
                b += 1
            if b-a >= 3 and t[b-1]-t[a] >= min_ms-0.001:
                xy = np.median(points[a:b], axis=0)
                mad = np.median(abs(points[a:b]-xy), axis=0)
                events.append(dict(run=run, start=t[a], end=t[b-1],
                                   duration=round(t[b-1]-t[a], 2), count=b-a,
                                   x=float(xy[0]), y=float(xy[1]), mad=mad.tolist()))
                a = b
            else:
                a += 1

    for r in read:
        if r["status"] != "ok" or (block and r["ms"] - block[-1]["ms"] > 80):
            flush()
            block.clear()
            run += 1
        if r["status"] == "ok":
            block.append(r)
    flush()
    return events


def transitions(cells):
    """A row-stochastic prior over printed positions for left-to-right reading."""
    row = np.array([c["row"] for c in cells])
    col = np.array([c["col"] for c in cells])
    step = col[None, :] - col[:, None]
    lines = row[None, :] - row[:, None]
    same = lines == 0
    # A next-line jump becomes more plausible near the end of the current line.
    remaining = np.max(np.where(same, step, 0), axis=1, keepdims=True)
    forward = .58 * np.exp(-.5*((step-7)/3.2)**2) * (step > 0)
    refix = .23 * np.exp(-.5*(step/1.55)**2)
    regress = .12 * np.exp(-.5*((step+4)/3.5)**2) * (step < 0)
    sweep = .8*np.exp(-.5*((col[None, :]-1.2)/2.0)**2)*np.exp(-remaining/3)
    matrix = same*(forward+refix+regress) + (lines == 1)*sweep + .08/len(cells)
    return matrix / matrix.sum(axis=1, keepdims=True)


def decode(events, page, q, weight=.35):
    """Filter noisy landing positions. The soft prior cannot waive a spatial gate."""
    cells = page["cells"]
    xy = np.array([[c["x"], c["y"]] for c in cells])
    pitch = np.array([page["dx"], page["dy"]])
    noise = np.array(q["p90_px"] or pitch.tolist())
    trans = transitions(cells)
    prev = posterior = None
    for k, e in enumerate(events):
        center = np.array([e["x"], e["y"]])
        delta = (xy-center) / pitch
        sigma = np.maximum.reduce([noise/pitch/1.645, 1.4826*np.array(e["mad"])/pitch,
                                   np.array([.22, .19])])
        logp = -.5*((delta/sigma)**2).sum(axis=1)
        spatial = int(logp.argmax())
        linked = prev is not None and prev["run"] == e["run"] and e["start"]-prev["end"] <= 160
        if linked:
            diff = (center-[prev["x"], prev["y"]])/pitch
            kind = ("return" if diff[1] > .55 and diff[0] < -.5 else
                    "line shift" if abs(diff[1]) > .55 else
                    "forward" if diff[0] > .65 else
                    "regression" if diff[0] < -.65 else "nearby")
            e.update(dx_cells=round(float(diff[0]), 3), dy_lines=round(float(diff[1]), 3),
                     gap_ms=round(e["start"]-prev["end"], 2))
        else:
            kind = "start" if k == 0 else "restart"
            e.update(dx_cells=None, dy_lines=None, gap_ms=None)
        if linked and posterior is not None:
            prior = posterior @ trans
            logp += weight*np.log(prior)
        posterior = np.exp(logp - logp.max())
        posterior /= posterior.sum()
        idx = int(posterior.argmax())
        best = cells[idx]
        score = float(posterior[idx])
        # Allow for unprinted spaces and off-page fixations. A small confidence
        # margin at cell edges prevents rounding into the nearest visible letter.
        reason = None
        if q["reasons"]:
            reason = "session quality"
        elif np.any(np.abs(delta[idx]) >= .5):
            reason = "outside letter cell"
        elif np.any(np.abs(delta[idx]) + noise/pitch >= .5):
            reason = "near cell boundary"
        elif score < .70:
            reason = "ambiguous"
        if np.any(np.abs(delta[spatial]) > .75):
            posterior = None
        e.update(id=k+1, move=kind, letter=None if reason else best["letter"],
                 cell=None if reason else idx, score=None if reason else round(score, 4),
                 row=None if reason else best["row"]+1, col=None if reason else best["col"]+1,
                 abstain=reason, prior_changed=None if q["reasons"] else idx != spatial)
        prev = e


def analyze(plan, rows, weight=.35, min_ms=100, spread=.78):
    page = validate(plan)
    if not rows:
        raise ValueError("No samples.")
    trials = defaultdict(list)
    for r in rows:
        if r["settled"]:
            trials[r["trial"]].append(r)
    beta, pose, nfit = fit(plan, trials)
    apply_mapping(rows, beta, pose)
    targets = check_targets(plan, page, trials)
    read = [r for r in rows if r["phase"] == "read"]
    seg = next(s for s in plan["segments"] if s["phase"] == "read")
    q = quality(page, targets, read, seg["end_ms"]-seg["start_ms"])
    q.update(fit_count=nfit, mapping=beta.tolist())
    events = fixations(read, np.array([page["dx"], page["dy"]]), min_ms, spread)
    decode(events, page, q, weight)
    q.update(fixations=len(events), calls=sum(e["cell"] is not None for e in events),
             median_ms=float(np.median([e["duration"] for e in events])) if events else None,
             moves=dict(Counter(e["move"] for e in events)))
    return dict(page=page, quality=q, targets=targets, events=events, read_start=seg["start_ms"],
                read_end=seg["end_ms"], settings=dict(prior=weight, min_ms=min_ms, spread=spread))
