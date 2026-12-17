"""Fullscreen acquisition controlled by the local EyeTrack application."""
from collections import defaultdict
from contextlib import closing
import json
import secrets
import sys
import time
import numpy as np
import facial
import optics
from alphabet import LETTERS, RETURN, END
from protocol import make_plan, layout
from live import View, BG, ACCENT, FG, capture
from model import apply_mapping, fit, fraction
from memory import Memory
from vision import tracker


def build(task, order, probe, optical=False, pilot=False):
    seq=[]
    def put(phase,duration,**kw):
        t=seq[-1]["end_ms"] if seq else 0
        seq.append(dict(phase=phase,start_ms=t,end_ms=t+duration,**kw))
    base=make_plan()["segments"]
    seq.extend([dict(s) for s in base if s["phase"] in ("ready","fit","check")])
    if optical:
        put("opt_ref",2200,x=600,y=360,settle_ms=600)
    if task=="letter":
        put("explain",3000,message="Follow the dot to each letter and back")
        put("anchor",1150)
        for index,(_,char) in enumerate(order):
            if pilot and index and index%3==0:
                # Keep the scored windows identical. Give the reader a brief
                # blink break and a fresh left anchor between groups of three.
                put("explain",1550,message="Rest your eyes")
                put("anchor",1150)
            put("glyph",RETURN,stimulus=char)
            put("anchor",END-RETURN)
    else:
        put("explain",2300,message="Read each passage naturally")
        for _,body in order:
            put("rest",1000)
            put("passage",6000,stimulus=body)
    put("finish",1500)
    for x,y in [(600,360),(235,220),(965,500)]:
        put("drift",1150,x=x,y=y,settle_ms=800)
    if probe:
        put("explain",3600,message="Type each letter you see once\nSix letters, no Enter needed")
        for ch in secrets.SystemRandom().sample(LETTERS,6):
            put("rest",450)
            put("probe",1650,stimulus=ch,rt_us=None,correct=False)
    return dict(segments=seq, task=task,probe=probe,optics=optical)


class StudyView(View):
    def __init__(self,root,plan):
        super().__init__(root,make_plan())
        self.plan=plan
        root.title("EyeTrack • Recording")
        self.active=None
        action=("Look at the left dot, then each letter, then back at the dot."
                if plan["task"]=="letter" else "Read each new passage at your usual pace.")
        self.directions="Follow the calibration dots with your eyes.\n"+action
        self.privacy="Only gaze measurements and test results are saved on this computer."
        if plan.get("optics"):
            self.privacy="Relative gaze and optical measurements only. No video saved."
        if plan["task"]=="optics":
            self.directions="Follow the dots with your eyes for ten seconds.\nKeep your head still. Use steady, normal room lighting."
            self.privacy="Camera check only. No images or recordings saved."
        root.bind("<KeyPress>",self.key,add="+")
        root.focus_force()

    def key(self,event):
        if self.active is None or not event.char or event.char.upper() not in LETTERS:
            return
        s,t0=self.active
        elapsed=(time.perf_counter_ns()-t0)//1000
        if 80000<=elapsed<1650000:
            s.update(rt_us=elapsed,correct=event.char.upper()==s["stimulus"])
            self.active=None
            self.canvas.delete("all")
            self.dot(600,360,6,ACCENT)

    def rendered(self,s,start):
        tick=time.perf_counter_ns()
        s["onset_us"]=round((tick-start*1e9)/1000)
        if s["phase"]=="probe":
            self.active=(s,tick)

    def show(self,s):
        self.active=None
        self.canvas.delete("all")
        phase=s["phase"]
        if phase=="opt_ref":
            self.dot(s["x"],360,16,ACCENT)
            self.dot(s["x"],360,6,BG)
            self.dot(s["x"],360,2,FG)
        elif phase in ("anchor","rest"):
            x=300 if phase=="anchor" else 600
            self.dot(x,360,14,ACCENT)
            self.dot(x,360,5,BG)
        elif phase in ("glyph","probe"):
            self.label(900 if phase=="glyph" else 600,360,s["stimulus"],112,FG,"Consolas","bold")
        elif phase=="passage":
            page=layout(s["stimulus"])
            for c in page["cells"]:
                self.label(c["x"],c["y"],c["letter"],min(76,page["dx"]*.82),FG,"Consolas","bold")
        elif phase=="explain":
            self.label(600,360,s["message"],37,weight="bold")
        else:
            super().show(s)


def project(plan,rows,order):
    trials=defaultdict(list)
    for r in rows:
        if r["settled"]:
            trials[r["trial"]].append(r)
    beta,pose,_=fit(plan,trials)
    apply_mapping(rows,beta,pose)
    checks,drift=[],[]
    for idx,s in enumerate(plan["segments"]):
        if s["phase"] not in ("check","drift"):
            continue
        pts=[[r["x"],r["y"]] for r in trials[idx] if r["status"]=="ok"]
        if len(pts)>=3:
            # A coarse, fixed screen-space gate independent of passage and letters.
            err=np.linalg.norm(np.median(pts,axis=0)-[s["x"],s["y"]])
            (checks if s["phase"]=="check" else drift).append(err)
    if len(checks)<6 or np.median(checks)>180 or len(drift)<2 or np.median(drift)>210:
        raise ValueError("Calibration or final drift error too large. Center your face and repeat.")
    results=[]
    reference=facial.baseline(rows) if plan.get("facial") else None
    if plan.get("optics"):
        optical=optics.baseline([r for r in rows if r["phase"]=="opt_ref" and r["settled"]])
    for i,s in enumerate(plan["segments"]):
        if s["phase"] not in ("glyph","passage"):
            continue
        label=order[len(results)][0]
        if "onset_us" not in s or "onset_us" not in plan["segments"][i+1]:
            results.append((label,[],"Dropped display update."))
            continue
        ts=s["onset_us"]/1000
        dt=plan["segments"][i+1]["onset_us"]/1000-ts
        glyph=s["phase"]=="glyph"
        if abs(dt-(RETURN if glyph else 6000))>90:
            results.append((label,[],"Display timing was unstable."))
            continue
        # Exclude identity, stimulus layout, labels, trial number and camera metadata.
        # The fixed schedule provides the cue-relative time origin.
        window=[r for r in rows if (-400 if glyph else 0)<=r["ms"]-ts<(END if glyph else 6000)]
        pts=[[round(r["ms"]-ts,3),r["x"],r["y"]] for r in window]
        item=(label,pts,None)
        if plan.get("facial"):
            item+=(facial.summarize(window,reference),)
        if plan.get("optics"):
            if len(item)==3:
                item+=(None,)
            item+=(optics.summarize(window,optical),bool(plan.get("facial")))
        results.append(item)
    return results


def emit(**msg):
    print("EYE "+json.dumps(msg),flush=True)


def await_reader(count,model):
    """Allow the reader to take their seat before accessing the webcam."""
    import tkinter as tk
    root=tk.Tk()
    root.title("EyeTrack · Augmented A–Z test")
    root.configure(bg=BG,padx=28,pady=24)
    root.resizable(False,False)
    result=[]
    def start(*_):
        result.append(True)
        root.destroy()
    def line(message,size,color=FG):
        tk.Label(root,text=message,bg=BG,fg=color,font=("Segoe UI",size),
                 justify="left",wraplength=500).pack(anchor="w",pady=6)
    line("A–Z  /  BLIND TEST",10,ACCENT)
    line(f"{count} letters ready",21)
    line(f"{model.parents} real examples and {model.generated} training variations. "
         "Your new eye movements will be scored with both models.",11)
    line("Center your face and press Space in the camera preview. Follow the dots, "
         "look at each letter, then return to the left dot. Rest between groups of three.",11)
    line("Camera off until you start. Results stay local. No video saved.",10,ACCENT)
    buttons=tk.Frame(root,bg=BG)
    buttons.pack(fill="x",pady=(14,0))
    tk.Button(buttons,text="Open webcam",command=start,bg=ACCENT,font=("Segoe UI",12),padx=14).pack(side="left")
    tk.Button(buttons,text="Cancel",command=root.destroy,font=("Segoe UI",12),padx=10).pack(side="right")
    root.bind("<Escape>",lambda _:root.destroy())
    root.bind("<Return>",start)
    root.update_idletasks()
    root.geometry(f"+{max(0,(root.winfo_screenwidth()-root.winfo_width())//2)}+{max(0,(root.winfo_screenheight()-root.winfo_height())//2)}")
    root.attributes("-topmost",True)
    root.after(1800,lambda:root.attributes("-topmost",False))
    root.after(300000,root.destroy)
    root.mainloop()
    if not result:
        raise ValueError("Test closed before the camera opened. Restart from Alphabet.")


def run(config):
    db=Memory(config["db"])
    task,mode=config["task"],config["mode"]
    if task=="blind100":
        import blind_capture
        result=blind_capture.run(db,config,emit)
        emit(phase="done",**result)
        return
    if task=="motion":
        import free_read
        data=free_read.record(config,emit)
        emit(phase="done",percent=100,motion_id=db.motion_save(data,mode))
        return
    if task=="optics":
        emit(phase="preview",percent=0)
        with closing(tracker("face")) as detector:
            detector.capture_optics=True
            rows=capture(config["device"],detector,optics.check_plan(),view_factory=StudyView,
                progress=lambda phase,ms,total,rows:emit(phase="optical check",percent=int(100*ms/total)))
        emit(phase="done",percent=100,optical=optics.check(rows))
        return
    pilot=None
    if task=="pilot":
        import augment
        emit(phase="Generating training variations",percent=0)
        bank,order=augment.plan(db,config["limit"])
        pilot=augment.Model(bank)
        task="letter"
        if config.get("wait_for_reader"):
            emit(phase="Ready · choose Open webcam in the EyeTrack window",percent=0)
            await_reader(len(order),pilot)
    else:
        order=db.schedule(task,mode,config.get("selected"))
    if task=="letter" and mode=="train" and config.get("quick"):
        order=order[:3]
    plan=build(task,order,config.get("probe",False),bool(config.get("optics")),pilot is not None)
    plan["facial"]=bool(config.get("facial"))
    emit(phase="preview",percent=0)
    def update(phase,ms,total,rows):
        emit(phase=phase,percent=int(100*ms/total),tracking=round(fraction(rows[-60:])*100))
    with closing(tracker("face")) as detector:
        detector.capture_face=plan["facial"]
        detector.capture_optics=plan["optics"]
        rows=capture(config["device"],detector,plan,view_factory=StudyView,progress=update)
    emit(phase="analyzing",percent=99)
    data=project(plan,rows,order)
    probes=[dict(rt_us=s["rt_us"],correct=s["correct"],onset_us=s.get("onset_us"))
            for s in plan["segments"] if s["phase"]=="probe"]
    ids=db.save(task,mode,data,rating=config.get("rating"),probes=probes,energy=config.get("energy"),pilot=pilot)
    emit(phase="done",percent=100,ids=ids,pilot=pilot is not None)


if __name__=="__main__":
    try:
        run(json.loads(sys.stdin.readline()))
    except Exception as e:
        emit(phase="error",error=str(e) or "Camera session could not finish.")
        sys.exit(1)
