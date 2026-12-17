"""Exploratory ablations on four known SB-SAT readings with a held-out reader."""
from benchmark_motion import SHA256,Path,hashlib,csv,defaultdict,np,sys,json


def summary(x):
    return np.r_[x.mean(0),x.std(0),np.percentile(x,[10,50,90],axis=0).ravel()]


def axes(rows):
    angle,amp,speed,dwell,pupil=rows.T
    r=np.radians(angle)
    u,v=np.cos(r),np.sin(r)
    geo=summary(np.c_[u,v,np.log(amp)])
    # This is an event-index spectrum of reported mean velocities.
    # It is not an STFT of camera frames and has no Hz interpretation.
    velocity=np.c_[u*speed,v*speed]
    windows=np.array([velocity[i:i+32] for i in range(0,len(rows)-31,8)])
    power=np.abs(np.fft.rfft(windows*np.hamming(32)[None,:,None],axis=1))**2
    spec=np.array([np.log1p(b.mean(axis=1)) for b in np.array_split(power,4,axis=1)])
    spectral=np.r_[spec.mean(1).ravel(),spec.std(1).ravel()]
    t=np.log(dwell)
    timing=np.r_[summary(t),np.std(np.diff(t)),np.mean(abs(np.diff(t)))]
    back=u<-.7071
    turn=(u[:-2]>.7071)&back[1:-1]&(u[2:]>.7071)
    # Right, left, right is a proxy. Left jumps include line changes.
    retrace=np.r_[back.mean(),turn.mean(),(back[1:]&back[:-1]).mean(),
                  (back&(amp<np.median(amp))).mean(),np.mean((t-t.mean())*back)]
    pupil=np.log(pupil/np.median(pupil))
    pupilshape=np.r_[summary(pupil),np.std(np.diff(pupil)),np.mean(pupil[-40:])-np.mean(pupil[:40])]
    return [geo,spectral,timing,retrace,pupilshape]


def run(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Use the pinned SB-SAT data.")
    data=defaultdict(lambda:defaultdict(list))
    with path.open(encoding="utf8",errors="replace",newline="") as f:
        for row in csv.DictReader(f):
            if row["type"]!="reading" or row["PREVIOUS_SAC_CONTAINS_BLINK"]!="false":
                continue
            try:
                a,x,s,t,p=map(float,[row[k] for k in ("PREVIOUS_SAC_ANGLE","PREVIOUS_SAC_AMPLITUDE",
                    "PREVIOUS_SAC_AVG_VELOCITY","CURRENT_FIX_DURATION","CURRENT_FIX_PUPIL")])
                if min(x,s,t,p)<=0 or not np.isfinite([a,x,s,t,p]).all():
                    continue
            except ValueError:
                continue
            data[row["RECORDING_SESSION_LABEL"]][row["book_name"]].append([a,x,s,t,p])
    participants=[[axes(np.array(raw[b][:250])) for b in sorted(raw)] for raw in data.values()
                  if len(raw)==4 and min(map(len,raw.values()))>=250]
    y=np.eye(4)
    rng=np.random.default_rng(1)
    idx=rng.integers(len(participants),size=(5000,len(participants)))
    result=[]
    prev=None
    for name,which in (("Movement geometry",[0]),("Velocity spectrum",[0,1]),
                       ("Fixation timing",[0,1,2]),("Retracing",[0,1,2,3]),
                       ("Pupil variation",[0,1,2,3,4])):
        x=np.array([[np.concatenate([s[k] for k in which]) for s in person] for person in participants])
        scores=[]
        for i in range(len(x)):
            raw=np.delete(x,i,0).reshape(-1,x.shape[-1])
            mean,sd=raw.mean(0),np.maximum(raw.std(0),1e-6)
            z=(raw-mean)/sd
            w=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@np.tile(y,(len(x)-1,1)))
            pred=(x[i]-mean)/sd@w
            scores.append((np.argmax(pred,axis=1)==np.arange(4)).mean())
        hits=np.asarray(scores)
        delta=hits-prev if prev is not None else hits-.25
        result.append(dict(name=name,correct=int(round(hits.sum()*4)),trials=len(x)*4,
            readers=len(x),accuracy=round(float(hits.mean()),5),
            delta=round(float(delta.mean()),5),
            interval=np.quantile(delta[idx].mean(1),[.025,.975]).round(5).tolist()))
        prev=hits
    return result


if __name__=="__main__":
    result=run(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2),encoding="utf8")
