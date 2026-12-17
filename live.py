"""Participant view. Render on a fixed canvas so the layout stays calibrated."""
import threading
import time
from collections import deque, defaultdict
import tkinter as tk
import cv2
import numpy as np
from model import fit, apply_mapping, fixations, decode, fraction, rate
from protocol import W, H, at, validate, observation


BG, FG, MUTED, ACCENT, AMBER = "#101f2b", "#f7f6ec", "#acc1d1", "#74e6c7", "#ffc584"


class Camera:
    """A single-slot buffer favors recent frames over a growing webcam backlog."""
    def __init__(self, device):
        self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Cannot open webcam. Close other camera apps or try --camera 1.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.buffer = deque(maxlen=1)
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _loop(self):
        try:
            while not self.stopped.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    break
                self.buffer.append((time.perf_counter(), frame))
        finally:
            self.cap.release()
            self.stopped.set()

    def close(self):
        self.stopped.set()
        self.worker.join(2)


class View:
    directions = ("Follow each dot. Then look at each highlighted letter.\n"
                  "Read the final passage naturally and follow the last three dots.")
    privacy = "Only gaze data and results will be saved locally. Video recording is off."
    def __init__(self, root, plan):
        self.root, self.plan, self.page = root, plan, validate(plan)
        root.title("Reading Lab")
        root.configure(bg=BG)
        root.attributes("-fullscreen", True)
        self.scale = min(root.winfo_screenwidth()/W, root.winfo_screenheight()/H)
        self.canvas = tk.Canvas(root, width=round(W*self.scale), height=round(H*self.scale),
                                bg=BG, highlightthickness=0)
        self.canvas.pack(expand=True)
        self.cancel = self.start = False
        root.bind("<Escape>", self.stop)
        root.protocol("WM_DELETE_WINDOW", self.stop)
        root.bind("<space>", self.begin)

    def stop(self, *_):
        self.cancel = True

    def begin(self, *_):
        self.start = True

    def label(self, x, y, text, size=23, color=FG, font="Segoe UI", weight="normal"):
        s = self.scale
        self.canvas.create_text(x*s, y*s, text=text, fill=color, justify="center",
                                font=(font, -round(size*s), weight))

    def dot(self, x, y, r, color):
        s = self.scale
        self.canvas.create_oval((x-r)*s, (y-r)*s, (x+r)*s, (y+r)*s, fill=color, outline="")

    def preview(self, frame, status, fps, record):
        self.canvas.delete("all")
        self.label(600, 48, "R E A D I N G    L A B     /     C A M E R A   C H E C K", 15, ACCENT)
        self.label(600, 101, "Center your face and keep your head still", 36, weight="bold")
        img = cv2.flip(frame, 1)
        h, w = img.shape[:2]
        f = min(480/w, 266/h) * self.scale
        img = cv2.resize(img, (round(w*f), round(h*f)), interpolation=cv2.INTER_AREA)
        self.photo = tk.PhotoImage(data=cv2.imencode(".ppm", img)[1].tobytes(), format="PPM")
        self.canvas.create_image(600*self.scale, 275*self.scale, image=self.photo)
        ok = status == "ok"
        message = "Tracking both eyes" if ok else status.replace("_", " ").title()
        self.label(600, 438, f"{message}    /    {fps:.0f} fps", 21, ACCENT if ok else AMBER)
        self.label(600, 494, self.directions, 22)
        self.label(600, 568, "Space   /   Start test         Esc   /   Exit", 26, weight="bold")
        self.label(600, 628, "Recording enabled • face video and gaze data will be saved" if record
                   else self.privacy,
                   18, AMBER if record else MUTED)
        self.label(600, 668, "Run this test only with the reader’s consent.", 16, MUTED)

    def show(self, segment):
        self.canvas.delete("all")
        phase = segment["phase"]
        if phase in ("fit", "check", "drift"):
            x, y = segment["x"], segment["y"]
            self.dot(x, y, 16, ACCENT)
            self.dot(x, y, 6, BG)
            self.dot(x, y, 2, FG)
        elif phase in ("cue", "read"):
            for c in self.page["cells"]:
                x, y, i = c["x"], c["y"], c["id"]
                selected = phase == "cue" and segment["target"] == i
                if selected:
                    self.dot(x, y, min(60, self.page["dx"]*.48), ACCENT)
                letter = self.plan["cues"][i] if phase == "cue" else c["letter"]
                self.label(x, y, letter, min(76, self.page["dx"]*.82),
                           BG if selected else FG, "Consolas", "bold")
        else:
            msg = {"ready":"Follow the dots with your eyes",
                   "instructions":"Look at the highlighted letter",
                   "prepare":"Read the next passage naturally",
                   "finish":"Follow the final three dots"}[phase]
            self.label(600, 350, msg, 42, weight="bold")


class Monitor:
    """Log provisional movement counts while leaving the reading screen still."""
    def __init__(self, plan, rows, settings):
        trials = defaultdict(list)
        for r in rows:
            if r["settled"]:
                trials[r["trial"]].append(r)
        self.beta, self.pose, _ = fit(plan, trials)
        self.page = validate(plan)
        self.pitch = np.array([self.page["dx"], self.page["dy"]])
        self.settings = settings
        self.last = 0
        self.window = deque()

    def add(self, sample):
        r = sample.copy()
        apply_mapping([r], self.beta, self.pose)
        self.window.append(r)
        while self.window[0]["ms"] < r["ms"] - 3000:
            self.window.popleft()
        if r["ms"] - self.last < 1000 or len(self.window) < 3:
            return
        self.last = r["ms"]
        prior, minimum, spread = self.settings
        events = fixations(self.window, self.pitch, minimum, spread)
        decode(events, self.page, {"p90_px":None,"reasons":["pending drift check"]}, prior)
        move = events[-1]["move"] if events else "no stable gaze"
        print(f"Recent window | {rate(self.window):.1f} fps | {fraction(self.window):.0%} tracked"
              f" | {len(events)} fixations | {move} | estimates pending final checks", flush=True)


def capture(device, detector, plan, record_path=None, settings=(.35,100,.78),
            view_factory=None, progress=None):
    root = tk.Tk()
    camera = writer = None
    rows, times = [], []
    try:
        view = (view_factory or View)(root, plan)
        view.label(600, 360, "Opening webcam…", 32)
        root.update()
        camera = Camera(device)
        start, current, last_preview, monitor = None, -1, 0, None
        last_frame = time.perf_counter()
        recent = deque(maxlen=30)
        while not view.cancel:
            root.update()
            now = time.perf_counter()
            if start is not None:
                elapsed = (now-start)*1000
                idx, s = at(plan, elapsed)
                if idx < 0:
                    break
                if idx != current:
                    current = idx
                    view.show(s)
                    root.update_idletasks()
                    if hasattr(view, "rendered"):
                        view.rendered(s, start)
                    if progress:
                        progress(s["phase"],elapsed,plan["segments"][-1]["end_ms"],rows)
                    valid = sum(r["status"]=="ok" for r in rows)
                    print(f"{elapsed/1000:5.1f}s   {s['phase']:13}   "
                          f"{valid}/{len(rows)} usable frames", flush=True)
                    if s["phase"] == "read":
                        try:
                            monitor = Monitor(plan, rows, settings)
                        except ValueError as exc:
                            print(f"Monitoring paused. {exc}", flush=True)
            if not camera.buffer:
                if camera.stopped.is_set() or now-last_frame > 8:
                    raise RuntimeError("Webcam stopped supplying frames.")
                time.sleep(.002)
                continue
            t, frame = camera.buffer.pop()
            last_frame = now
            eye = detector.read(frame)
            if start is None:
                recent.append((t, eye.status))
                if t-last_preview > .075:
                    fps = (len(recent)-1)/max(.001, t-recent[0][0])
                    view.preview(frame, eye.status, fps, bool(record_path))
                    if getattr(detector,"capture_optics",False):
                        from optics import preview
                        view.label(600,702,preview(eye.optic),17,ACCENT)
                    last_preview = t
                if view.start:
                    view.start = False
                    if eye.status == "ok" and sum(s=="ok" for _, s in recent) >= 5:
                        if record_path:
                            writer = cv2.VideoWriter(str(record_path),
                                cv2.VideoWriter_fourcc(*"MJPG"), 30, frame.shape[1::-1])
                            if not writer.isOpened():
                                raise RuntimeError("Unable to start the optional AVI recording.")
                        start = time.perf_counter()
                    else:
                        view.label(600, 700, "Wait for stable tracking, then press Space.", 18, AMBER)
                continue
            if t < start:
                continue
            stamp = round((t-start)*1000, 4)
            rows.append(observation(stamp, eye, plan))
            if monitor is not None and rows[-1]["phase"] == "read":
                monitor.add(rows[-1])
            if writer:
                writer.write(frame)
                times.append(stamp)
        if view.cancel:
            if view_factory:
                raise RuntimeError("Session cancelled. No new trials were saved.")
            raise RuntimeError("Test cancelled. Any partial video remains in the session folder.")
        if writer:
            plan["frame_times_ms"] = times
        return rows
    finally:
        if camera:
            camera.close()
        if writer:
            writer.release()
        root.destroy()
