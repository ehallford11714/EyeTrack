"""Unprompted reading. Only the face webcam is opened. No screen capture."""
from contextlib import closing
import time
import tkinter as tk

from live import Camera,View,ACCENT,BG
from vision import tracker
import motion
import optics


def record(config,emit):
    root=tk.Tk()
    camera=None
    emit(phase="preview",percent=0)
    try:
        # Reuse only the preview drawing helpers. No display text, calibration
        # points, coordinate mapping or letter/word targets are constructed.
        view=object.__new__(View)
        view.scale=min(root.winfo_screenwidth()/1200,root.winfo_screenheight()/720)
        view.directions="Place your own text behind this window.\nAfter Space, wait for Read now. Keep your head steady."
        view.privacy="Saves movement measurements. No face video or screen recording."
        root.title("EyeTrack · Unknown text")
        root.attributes("-fullscreen",True)
        root.configure(bg=BG)
        view.canvas=tk.Canvas(root,width=round(1200*view.scale),height=round(720*view.scale),bg=BG,highlightthickness=0)
        view.canvas.pack(expand=True)
        flags={"start":False,"cancel":False,"finish":False}
        root.bind("<Escape>",lambda e:flags.update(cancel=True))
        root.bind("<space>",lambda e:flags.update(start=True))
        root.protocol("WM_DELETE_WINDOW",lambda:flags.update(cancel=True))
        view.label(600,360,"Opening webcam…",30)
        root.update()
        camera=Camera(config["device"])
        begin=None
        limit=config["seconds"]
        samples=[]
        optical=[]
        reference=[]
        reference_start=None
        recent=[]
        last=time.perf_counter()
        previous=None
        with closing(tracker("face")) as detector:
            detector.capture_optics=bool(config.get("optics"))
            while True:
                root.update()
                if flags["cancel"]:
                    raise ValueError("Cancelled. No recording saved.")
                now=time.perf_counter()
                if begin and (flags["finish"] or now-begin>=limit):
                    break
                if not camera.buffer:
                    if camera.stopped.is_set() or now-last>8:
                        raise ValueError("Camera stopped sending frames.")
                    time.sleep(.003)
                    continue
                t,frame=camera.buffer.pop()
                last=now
                eye=detector.read(frame)
                if begin is None:
                    recent=(recent+[(t,eye.status)])[-20:]
                    fps=(len(recent)-1)/max(.001,t-recent[0][0])
                    if reference_start is None:
                        view.preview(frame,eye.status,fps,False)
                        if detector.capture_optics:
                            view.label(600,702,optics.preview(eye.optic),17,ACCENT)
                        if not flags["start"]:
                            continue
                        flags["start"]=False
                        if len(recent)<5 or any(s!="ok" for _,s in recent[-5:]):
                            view.label(600,700,"Wait for tracking, then press Space.",18,ACCENT)
                            continue
                        if detector.capture_optics:
                            view.canvas.delete("all")
                            view.dot(600,360,14,ACCENT)
                            view.label(600,480,"Look at the center dot",22)
                            root.update_idletasks()
                            reference_start=time.perf_counter()
                            continue
                    elif t-reference_start<2.2:
                        if t-reference_start>=.6:
                            reference.append(optics.sample((t-reference_start)*1000,eye))
                        continue
                    root.attributes("-fullscreen",False)
                    root.attributes("-topmost",True)
                    view.canvas.destroy()
                    root.geometry("310x88+10+10")
                    note=tk.Label(root,text="Get ready",font=("Segoe UI",13),bg=BG,fg=ACCENT)
                    note.pack(pady=4)
                    tk.Button(root,text="Finish reading",command=lambda:flags.update(finish=True)).pack()
                    root.update()
                    begin=time.perf_counter()+4
                    continue
                elapsed=t-begin
                ticks=int(elapsed//1)
                if previous!=ticks:
                    previous=ticks
                    note.config(text=f"Get ready · {-ticks}" if elapsed<0 else f"Read now · {limit-ticks} s left")
                    emit(phase="get ready" if elapsed<0 else "reading",percent=max(0,int(100*elapsed/limit)))
                if 0<=elapsed<limit:
                    if detector.capture_optics:
                        optical.append(optics.sample(elapsed*1000,eye))
                    samples.append([(t-begin)*1000,eye.u if eye.status=="ok" else None,
                                    eye.v if eye.status=="ok" else None])
        emit(phase="analyzing",percent=99)
        signal=motion.measurements(samples)
        if optical:
            signal["optics"]=optics.summarize(optical,optics.baseline(reference))
        return signal
    finally:
        if camera:
            camera.close()
        root.destroy()
