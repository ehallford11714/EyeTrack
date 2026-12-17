"""Self-paced, resumable webcam acquisition. Only the current stimulus is drawn."""
from contextlib import closing
import secrets
import time
import tkinter as tk
import blind
from live import Camera,View,BG,FG,MUTED,ACCENT,AMBER
from protocol import make_plan
from vision import tracker


class Reader(View):
    directions="Read each passage once at your natural pace. Press Space when finished.\nEsc pauses the block. Completed readings are saved."
    privacy="Only eye movements and study results are saved locally. No video."

    def __init__(self,root):
        super().__init__(root,make_plan())
        root.title("EyeTrack · Blind reading study")
        root.focus_force()
        self.last_press=0.

    def begin(self,*_):
        tick=time.perf_counter()
        if tick-self.last_press>.38:
            self.start=True
        self.last_press=tick

    def ready(self,number,error):
        self.canvas.delete("all")
        self.label(600,162,f"BLOCK  {(number-1)//10+1}   /   10",17,ACCENT)
        self.label(600,236,f"Reading {number} of 100",42,weight="bold")
        if error:
            self.label(600,305,"This recording needs another try",23,AMBER)
            self.label(600,350,error,17)
        else:
            self.label(600,334,"The previous reading is saved",22)
        self.label(600,439,"Press Space when ready",27,ACCENT,weight="bold")
        self.label(600,510,"Esc pauses the study and closes the camera",18,MUTED)

    def page_text(self,stimulus):
        self.canvas.delete("all")
        s=self.scale
        lines=stimulus["lines"]
        # Same fixed left edge within a format, including when two texts have
        # different line lengths. No moving UI or scoring feedback during capture.
        x=600-stimulus["columns"]*stimulus["size"]*.31
        y=360-(len(lines)-1)*stimulus["leading"]/2
        ids=[]
        for line in lines:
            ids.append(self.canvas.create_text(round(s*x),round(s*y),text=line,fill=FG,anchor="w",
                       font=(stimulus["font"],-round(stimulus["size"]*s))))
            y+=stimulus["leading"]
        self.label(600,654,"Space when finished     ·     Esc to pause",16,MUTED)
        return ids


def run(store,config,emit):
    uid=config["uid"]
    batch=blind.next_block(store,uid)
    if not batch:
        raise ValueError("This study is complete.")
    session=secrets.token_hex(8)
    first=batch[0][0]
    index=0
    root=tk.Tk()
    camera=None
    def update(phase):
        emit(phase=phase,percent=first+index,blind=True)
    try:
        view=Reader(root)
        view.label(600,360,"Opening webcam…",30)
        root.update()
        update("Camera check")
        camera=Camera(config["device"])
        phase="preview"
        recent=[]
        previous=0.
        last=time.perf_counter()
        with closing(tracker("face")) as detector:
            while index<len(batch):
                root.update()
                if view.cancel:
                    break
                if not camera.buffer:
                    if camera.stopped.is_set() or time.perf_counter()-last>8:
                        raise ValueError("Camera stopped. Completed trials are saved. Resume the block.")
                    time.sleep(.002)
                    continue
                t,frame=camera.buffer.pop()
                last=time.perf_counter()
                eye=detector.read(frame)
                press,view.start=view.start,False
                recent=(recent+[(t,eye.status)])[-20:]
                good=len(recent)>=5 and all(s=="ok" for _,s in recent[-5:])
                number,stimulus=batch[index]
                if phase in ("preview","ready"):
                    if phase=="preview" and t-previous>.08:
                        previous=t
                        view.preview(frame,eye.status,(len(recent)-1)/max(.001,t-recent[0][0]),False)
                    if press and not good:
                        view.canvas.delete("hint")
                        view.canvas.create_text(600*view.scale,599*view.scale,text="Center both eyes, then press Space again",
                            tags="hint",fill=AMBER,font=("Segoe UI",-round(17*view.scale)))
                    if press and good:
                        phase="center"
                        view.canvas.delete("all")
                        view.dot(600,360,9,ACCENT)
                        root.update_idletasks()
                        start=time.perf_counter()
                        update(f"Reading {number+1} of 100")
                elif phase=="center":
                    if t-start<1.1:
                        continue
                    view.page_text(stimulus)
                    root.update_idletasks()
                    start=time.perf_counter()
                    phase="read"
                    samples=[]
                elif phase=="read":
                    if t<start+.1:
                        continue
                    samples.append([(t-start)*1000,eye.u if eye.status=="ok" else None,
                                    eye.v if eye.status=="ok" else None])
                    if t-start>60:
                        break
                    if not press or t-start<2.25:
                        continue
                    view.canvas.delete("all")
                    view.label(600,360,"Checking the recording…",23)
                    root.update_idletasks()
                    error=blind.submit(store,uid,number,samples,session)
                    samples.clear()
                    if not error:
                        index+=1
                    if index==len(batch):
                        break
                    phase="ready"
                    view.ready(batch[index][0]+1,error)
                    update("Retry needed" if error else "Ready for the next reading")
        return dict(blind=True,finished=index==len(batch),saved=index,percent=first+index)
    finally:
        if camera is not None:
            camera.close()
        root.destroy()
