"""Run with python -m unittest -v. No camera or network access."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import numpy as np
import cv2

from fixture import generate
from model import analyze, fixations, transitions, decode, apply_mapping
from protocol import make_plan, layout, observation, validate, at
from reading_lab import process_video, save_results, parser, replay
from vision import Eye, FaceTracker, video_frames


def eye_landmarks(u=0, v=0, lid=6):
    pts = np.zeros((478, 2))
    for base, corners, lids, iris in [(240, (33, 133), (159, 145), 468),
                                        (340, (362, 263), (386, 374), 473)]:
        pts[list(corners)] = [(base-20, 220), (base+20, 220)]
        pts[list(lids)] = [(base, 220-lid), (base, 220+lid)]
        pts[iris] = [base+40*u, 220+40*v]
    return pts


def face_run():
    p = make_plan(seconds=2)
    rows = []
    for t in np.arange(0, p["segments"][-1]["end_ms"], 1000/30):
        _, s = at(p, t)
        x, y = s.get("x", 600), s.get("y", 360)
        if s["phase"] == "read":
            x, y = 348, 192
        e = FaceTracker.features(eye_landmarks((x-600)/5000, (y-360)/5200), 640, 480)
        rows.append(observation(t, e, p))
    return p, rows


class CaptureTests(unittest.TestCase):
    def test_face_geometry_and_blink(self):
        e = FaceTracker.features(eye_landmarks(.12, -.03), 640, 480)
        self.assertEqual(e.status, "ok")
        np.testing.assert_allclose([e.u, e.v], [.12, -.03])
        self.assertNotEqual(FaceTracker.features(eye_landmarks(lid=1), 640, 480).status, "ok")

    def test_mediapipe_portrait_and_empty_frame(self):
        import matplotlib
        path = Path(matplotlib.get_data_path())/"sample_data"/"grace_hopper.jpg"
        if not path.is_file():
            self.skipTest("Matplotlib sample unavailable")
        im = cv2.imread(str(path))
        d = FaceTracker()
        try:
            self.assertEqual(d.read(im).status, "ok")
            self.assertEqual(d.read(np.zeros_like(im)).status, "no_face")
        finally:
            d.close()

    def test_timestamp_mismatch_and_no_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"short.avi"
            v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (80, 60))
            for _ in range(3):
                v.write(np.zeros((60, 80, 3), np.uint8))
            v.release()
            self.assertEqual([t for t, _ in video_frames(path, [0, 32, 71])], [0, 32, 71])
            for times in ([0, 10], [0, 10, 20, 30], [10, 0, 25]):
                with self.assertRaises(ValueError):
                    list(video_frames(path, times))
            rows = process_video(path, None, "pupil")
            self.assertTrue(all(r["phase"] == "unmapped" and r["x"] is None for r in rows))

    def test_guided_window_with_mock_camera_and_recording(self):
        """Exercise Tk rendering, recording and timing without opening a webcam."""
        import live
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        root.withdraw()
        plan = make_plan(seconds=1)
        frame = np.full((100,160,3), 120, np.uint8)

        class FakeCamera:
            count = 0
            def __init__(self, device):
                self.buffer = self
            def pop(self):
                self.count += 1
                if self.count == 10:
                    view[0].begin()
                clock[0] += 1/30
                return clock[0], frame
            def close(self):
                pass

        class FakeDetector:
            def read(self, frame):
                _, s = at(plan, (clock[0]-10/30)*1000)
                return Eye("ok", (s.get("x", 348)-600)/5000, (s.get("y", 192)-360)/5200)

        cls, clock, view = live.View, [0.], []
        def make_view(*args):
            view.append(cls(*args))
            return view[0]

        with tempfile.TemporaryDirectory() as folder, patch.object(live, "Camera", FakeCamera), \
                patch.object(live, "View", make_view), patch.object(live.tk, "Tk", return_value=root), \
                patch.object(live, "time") as mock_time, patch("builtins.print"):
            mock_time.perf_counter.side_effect = lambda: clock[0]
            path = Path(folder)/"reader.avi"
            rows = live.capture(0, FakeDetector(), plan, path)
            self.assertEqual(len(rows), sum(1 for _ in video_frames(path, plan["frame_times_ms"])))
            self.assertEqual(analyze(plan, rows)["quality"]["cue_hits"], 12)

    def test_actual_mjpeg_round_trip_and_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            p = generate(out/"fixture.avi")
            rows = process_video(out/"fixture.avi", p, "pupil")
            args = parser().parse_args(["demo"])
            save_results(out, rows, p, "pupil", args)
            result = json.loads((out/"summary.json").read_text())
            self.assertTrue(result["synthetic"])
            self.assertEqual(result["quality"]["cue_hits"], 12)
            self.assertEqual([e["cell"] for e in result["events"]], p["truth"])
            moves = result["quality"]["moves"]
            self.assertTrue(all(k in moves for k in ("regression","return","restart","forward")))
            self.assertNotIn("__SESSION_JSON__", (out/"report.html").read_text("utf8"))
            for path in ("samples.csv", "targets.csv", "fixations.csv", "session.json"):
                self.assertGreater((out/path).stat().st_size, 100)
            plan2, rows2, mode = replay(out)
            self.assertEqual(mode, "pupil")
            rerun = analyze(plan2, rows2)
            for key in ("events", "targets", "quality"):
                self.assertEqual(rerun[key], result[key])
            self.assertFalse(any(e["prior_changed"] for e in analyze(plan2, rows2, weight=0)["events"]))

    def test_drift_withholds_letters(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder)/"drift.avi"
            p = generate(video, degraded=True)
            q = analyze(p, process_video(video, p, "pupil"))["quality"]
            self.assertTrue(q["fixations"])
            self.assertTrue(q["reasons"])
            self.assertEqual(q["calls"], 0)


class InferenceTests(unittest.TestCase):
    def test_face_features_to_letter_and_live_monitor(self):
        from live import Monitor
        p, rows = face_run()
        read = [r for r in rows if r["phase"] == "read"]
        monitor = Monitor(p, rows, (.35,100,.78))
        with patch("builtins.print") as log:
            for r in read:
                monitor.add(r)
            self.assertTrue(log.called)
        self.assertIsNone(read[0]["x"])
        result = analyze(p, rows)
        self.assertFalse(result["quality"]["reasons"])
        self.assertEqual(result["events"][0]["letter"], "H")

    def test_no_motion_no_calibration(self):
        p, rows = face_run()
        for r in rows:
            r.update(u=0, v=0)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            analyze(p, rows)

    def test_missing_validation_disables_inference(self):
        p, rows = face_run()
        for r in rows:
            if r["phase"] == "check":
                r["status"] = "no_face"
        q = analyze(p, rows)["quality"]
        self.assertIsNone(q["p90_px"])
        self.assertEqual(q["calls"], 0)

    def test_head_motion_rejected(self):
        r = observation(0, Eye("ok", 0, 0, .44, .5, .15))
        apply_mapping([r], np.eye(3,2), [.5, .5, .15])
        self.assertEqual(r["status"], "head_moved")
        self.assertIsNone(r["x"])

    def test_blink_and_gap_split_fixations(self):
        rows = [dict(ms=t,x=20,y=20,status="ok") for t in range(0, 600, 25) if t<300 or t>=400]
        rows[6]["status"]="closed_or_occluded"
        events = fixations(rows, np.array([100,100]))
        self.assertEqual(len(events), 3)
        self.assertEqual(len({e["run"] for e in events}), 3)
        self.assertEqual(fixations(rows[:4], np.array([100,100])), [])

    def test_model_is_normalized_and_cannot_force_a_guess(self):
        page = layout("BOOKS")
        m = transitions(page["cells"])
        np.testing.assert_allclose(m.sum(axis=1), 1)
        self.assertTrue(np.all(m > 0))
        self.assertEqual(page["cells"][1]["letter"], page["cells"][2]["letter"])
        c = page["cells"][1]
        events = [dict(x=x,y=c["y"],mad=[0,0],run=0,start=200*i,end=200*i+150)
                  for i,x in enumerate((c["x"], c["x"]+page["dx"]*.49, -70))]
        decode(events, page, dict(reasons=[],p90_px=[7,8]), weight=1)
        self.assertEqual(events[0]["cell"], 1)
        self.assertIsNone(events[1]["cell"])
        self.assertIsNone(events[2]["cell"])

    def test_layout_and_manifest_errors(self):
        for text in ("", "A", "ok|bad3", "a|b|c|d", "a"*25):
            with self.assertRaises(ValueError):
                layout(text)
        p = make_plan()
        p["segments"][1]["start_ms"] = 0
        with self.assertRaises(ValueError):
            validate(p)


if __name__ == "__main__":
    unittest.main()
