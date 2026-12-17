"""Reading Lab entry point. See README.md for protocol and limitations."""
import argparse
from contextlib import closing
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import webbrowser
import cv2
from model import analyze, fraction, rate
from protocol import make_plan, observation, validate
from vision import Eye, tracker, video_frames


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        columns = fields if fields else list(rows[0])
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def process_video(path, plan, mode, fps=None):
    rows = []
    times = plan.get("frame_times_ms") if plan else None
    if times is not None and fps is not None:
        raise ValueError("Recorded timestamps and --fps cannot both be used.")
    with closing(tracker(mode)) as detector, closing(video_frames(path, times, fps)) as frames:
        for t, frame in frames:
            rows.append(observation(t, detector.read(frame), plan))
            if len(rows) % 300 == 0:
                print(f"Decoded {len(rows)} frames | {t/1000:.1f} s | "
                      f"{fraction(rows[-300:]):.0%} usable in recent frames", flush=True)
    return rows


def replay(folder):
    """Rebuild observations from local features without requiring face video."""
    plan = json.loads((folder/"session.json").read_text(encoding="utf-8-sig"))
    validate(plan)
    rows = []
    with (folder/"samples.csv").open(encoding="utf-8-sig", newline="") as f:
        for sample in csv.DictReader(f):
            t = float(sample["ms"])
            if not math.isfinite(t) or t < 0 or (rows and t <= rows[-1]["ms"]):
                raise ValueError("Invalid or out-of-order sample times.")
            values = [float(sample[k]) if sample[k] else None for k in ("u","v","cx","cy","width")]
            status = sample["status"]
            if status == "head_moved":
                status = "ok"  # Reapply the pose check after fitting.
            if status == "ok" and (None in values[:2] or
                    any(v is not None and not math.isfinite(v) for v in values)):
                raise ValueError("Invalid eye coordinates in samples.csv")
            rows.append(observation(t, Eye(status, *values), plan))
    return plan, rows, plan.get("mode", "pupil" if plan.get("synthetic") else "face")


def save_results(out, rows, plan, mode, args):
    if plan is None:
        write_csv(out/"samples.csv", rows)
        write_json(out/"summary.json", dict(frames=len(rows), usable=fraction(rows),
                                            fps=rate(rows), mode=mode, mapped=False))
        print(f"{len(rows)} frames, {fraction(rows):.1%} tracked. No known layout or calibration. "
              "Only eye features were exported.")
        return
    plan["mode"] = mode
    write_json(out/"session.json", plan)
    try:
        result = analyze(plan, rows, args.prior, args.min_ms, args.spread)
    finally:
        write_csv(out/"samples.csv", rows)
    q = result["quality"]
    result.update(mode=mode, synthetic=bool(plan.get("synthetic", False)),
                  opencv=cv2.__version__)
    result["trace"] = [[round(r["ms"]-result["read_start"], 2),
                        round(r["x"], 1) if r["x"] is not None else None,
                        round(r["y"], 1) if r["y"] is not None else None]
                       for r in rows if r["phase"] == "read"]
    write_json(out/"summary.json", result)
    write_csv(out/"fixations.csv", result["events"],
              "id start end duration count x y move dx_cells dy_lines gap_ms letter row col cell score prior_changed abstain".split())
    write_csv(out/"targets.csv", result["targets"],
              "phase trial target x y n predicted_x predicted_y err_x err_y hit".split())
    template = Path(__file__).with_name("report.html.in").read_text(encoding="utf-8")
    payload = json.dumps(result, allow_nan=False).replace("<", "\\u003c")
    (out/"report.html").write_text(template.replace("__SESSION_JSON__", payload), encoding="utf-8")
    print("Synthetic optical test" if result["synthetic"] else "Participant session")
    print(f"{q['read_fps']:.1f} fps | {q['valid_fraction']:.0%} usable reading frames | "
          f"{q['cue_hits']}/{q['cue_total']} correct prompted positions")
    print(f"{q['fixations']} fixations | {q['calls']} candidate letters")
    for reason in q["reasons"]:
        print("Letter estimates withheld:", reason)
    print("Report:", out/"report.html")
    if args.open:
        webbrowser.open((out/"report.html").as_uri())


def parser():
    ap = argparse.ArgumentParser(description="Test webcam gaze against known letter locations.")
    sub = ap.add_subparsers(dest="action", required=True)
    live = sub.add_parser("live", help="Guided face webcam test. Space starts, Esc exits.")
    live.add_argument("--camera", type=int, default=0)
    live.add_argument("--record", action="store_true", help="Also save reader.avi and exact frame times.")
    template = sub.add_parser("plan", help="Save a timed stimulus manifest without opening a camera.")
    for p in (live, template):
        p.add_argument("--text", default="THE OWL|FLIES AT|DUSK", help="Use | for a line break.")
        p.add_argument("--seconds", type=float, default=10)
        p.add_argument("--seed", type=int, default=17)
    video = sub.add_parser("video", help="Analyze a video file. Without a session, export eye features only.")
    video.add_argument("file", type=Path)
    video.add_argument("--session", type=Path)
    video.add_argument("--mode", choices=["face","pupil"], default="face")
    video.add_argument("--fps", type=float, help="Force constant frame rate when file timestamps are wrong.")
    rerun = sub.add_parser("replay", help="Reanalyze a session folder using saved eye features.")
    rerun.add_argument("folder", type=Path)
    demo = sub.add_parser("demo", help="Test with a synthetic dark-pupil MJPEG clip.")
    demo.add_argument("--drift", action="store_true", help="Deliberately make calibration fail validation.")
    for p in (live, video, demo, template, rerun):
        p.add_argument("--out", type=Path, help="Empty output folder. Default is a new folder under runs/.")
        if p is not template:
            p.add_argument("--open", action="store_true", help="Open the local report after analysis.")
            p.add_argument("--prior", type=float, default=.35, help="Reading-order weight, 0 for spatial only.")
            p.add_argument("--min-ms", type=float, default=100, help="Minimum stable sample span.")
            p.add_argument("--spread", type=float, default=.78, help="Max dispersion per axis in cell units.")
    return ap


def run(args):
    if args.action != "plan" and not (0 <= args.prior <= 1 and 0 < args.spread <= 2
                                      and 30 <= args.min_ms <= 2000):
        raise ValueError("Use --prior 0..1, --spread (0,2] and --min-ms 30..2000.")
    if getattr(args, "fps", None) is not None and not 0 < args.fps <= 5000:
        raise ValueError("Use a positive --fps of at most 5000.")
    out = (args.out or Path("runs")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty --out folder to avoid overwriting a session.")
    out.mkdir(exist_ok=True, parents=True)
    print("Session folder:", out, flush=True)
    mode = "face"
    if args.action in ("live", "plan"):
        plan = make_plan(args.text, args.seconds, args.seed)
        if args.action == "plan":
            write_json(out/"session.json", plan)
            return
        from live import capture
        with closing(tracker(mode)) as detector:
            rows = capture(args.camera, detector, plan, out/"reader.avi" if args.record else None,
                           (args.prior, args.min_ms, args.spread))
    elif args.action == "demo":
        from fixture import generate
        mode = "pupil"
        path = out/"fixture.avi"
        plan = generate(path, args.drift)
        rows = process_video(path, plan, mode)
    elif args.action == "replay":
        plan, rows, mode = replay(args.folder)
    else:
        mode = args.mode
        plan = json.loads(args.session.read_text(encoding="utf-8-sig")) if args.session else None
        if plan is not None:
            validate(plan)
        rows = process_video(args.file, plan, mode, args.fps)
    save_results(out, rows, plan, mode, args)


if __name__ == "__main__":
    try:
        run(parser().parse_args())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as exc:
        print(f"Reading Lab stopped. {exc}", file=sys.stderr)
        sys.exit(2)
