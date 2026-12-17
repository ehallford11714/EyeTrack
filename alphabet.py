"""Experimental A–Z signatures for isolated, cued out-and-back movements."""
import hashlib
import math
import string
import numpy as np
import codec

LETTERS = string.ascii_uppercase
RETURN = 950
END = 1750
# Feature names, presentation labels, units and minimum scale for robust scoring.
FIELDS = [
    ("latency","Response latency","ms",50),
    ("travel","Outward movement","ms",35),
    ("angle","Travel angle","°",6),
    ("amplitude","Distance","px",85),
    ("velocity","Mean travel speed","px/s",2000),
    ("interval","Inter-saccadic interval","ms",70),
    ("dwell","Target dwell","ms",70),
    ("scatter","Within-fixation spread","px",30),
    ("return_latency","Return latency","ms",50),
    ("return_travel","Return movement","ms",35),
    ("return_angle","Return angle","°",6),
    ("return_velocity","Mean return speed","px/s",2000),
    ("offset","Return endpoint error","px",65),
]
NAMES = [f[0] for f in FIELDS]
MIN_REPS = 2
VERSION = "alphabet-1"


def detect_leg(t, xy, base, goal, cue):
    """Bracket the movement by the observed samples crossing 20% and 80%."""
    vector = goal-base
    amplitude = float(np.linalg.norm(vector))
    if not 240 <= amplitude <= 1150:
        raise ValueError("Movement outside the expected range.")
    along = (xy-base) @ vector / amplitude**2
    region = np.flatnonzero((t >= cue) & (t < cue+680))
    for b in region:
        if b+1 >= len(t) or min(along[b:b+2]) < .8 or t[b+1]-t[b] > 90:
            continue
        before = np.flatnonzero((t < t[b]) & (t >= cue-90) & (along <= .2))
        if not len(before):
            continue
        a = int(before[-1])
        elapsed = float(t[b]-t[a])
        if (t[b]-cue < 65 or t[b]-cue > 650 or not 5 <= elapsed <= 260
                or np.diff(t[a:b+1]).max() > 90):
            raise ValueError("Movement timing was unresolved. Try again.")
        angle = math.degrees(math.atan2(-vector[1], vector[0]))
        return dict(start=float(t[a]), next_sample=float(t[a+1]), end=float(t[b]), angle=angle, duration=elapsed,
                    amplitude=amplitude, velocity=1000*amplitude/elapsed)
    raise ValueError("No clear out-and-back eye movement.")


def extract(points):
    """Only time relative to the cue, X and Y. No stimulus ID or image input."""
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a)<30:
        raise ValueError("Need a full letter trial including the starting fixation and return.")
    times = a[:,0]
    if not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
        raise ValueError("Use increasing times in milliseconds.")
    a = a[(times>=-400) & (times<END)]
    if len(a)<30 or a[0,0]>-220 or a[-1,0]<END-140:
        raise ValueError("Capture from 400 ms before the letter through the return at 1750 ms.")
    raw = a[:,0]
    fps = (len(raw)-1)*1000/(raw[-1]-raw[0])
    good = np.isfinite(a).all(axis=1) & (a[:,1]>=-120) & (a[:,1]<=1320) & (a[:,2]>=-72) & (a[:,2]<=792)
    coverage = float(good.mean())
    if coverage < .7 or fps < 18:
        raise ValueError("Need 70% usable samples and 18 fps.")
    t, xy = a[good,0], a[good,1:]
    def anchor(lo,hi):
        pts = xy[(t>=lo)&(t<hi)]
        if len(pts)<3:
            raise ValueError("Insufficient stable samples around the target.")
        return np.median(pts,axis=0)
    start, target, final = anchor(-310,0), anchor(550,RETURN), anchor(RETURN+500,END)
    if (target[0]-start[0]<230 or target[0]-final[0]<230 or
            np.linalg.norm(final-start)>300):
        raise ValueError("Look from the left dot to the letter and back.")
    out = detect_leg(t,xy,start,target,0)
    back = detect_leg(t,xy,target,final,RETURN)
    hold = (t>=out["end"]) & (t<=back["start"])
    dist = np.linalg.norm(xy-target,axis=1)
    # Sum observed time close to target. Do not credit missing samples as dwell.
    near = hold & (dist<140)
    delta = np.diff(t)
    dwell = float(delta[near[:-1]&near[1:]&(delta<90)].sum())
    if dwell < 150:
        raise ValueError("Target fixation too short or unstable.")
    vals = [out["start"],out["duration"],out["angle"],out["amplitude"],out["velocity"],
            back["start"]-out["end"],dwell,float(np.median(dist[hold])),
            back["start"]-RETURN,back["duration"],back["angle"],back["velocity"],
            float(np.linalg.norm(final-start))]
    features = dict(zip(NAMES,[round(x,2) for x in vals]))
    path = np.column_stack((t,xy)).round(2)
    signal=dict(key=hashlib.sha256(path.astype("<f8").tobytes()).hexdigest(),
                features=features,path=path.tolist(),coverage=round(coverage,3),fps=round(float(fps),1),
                duration=END, windows=[[out["start"],out["end"]],[back["start"],back["end"]]],
                latency_us=round(out["start"]*1000), sample_gap_us=round((out["next_sample"]-out["start"])*1000),
                resolution_ms=round(1000/fps,1))
    return codec.attach(signal,t,xy)


def vector(sample):
    return np.array([sample["features"][k] for k in NAMES], dtype=float)


def subtract(a,b):
    d = a-b
    for k in ("angle","return_angle"):
        i = NAMES.index(k)
        d[...,i] = (d[...,i]+180)%360-180
    return d


def template(samples):
    data = np.stack([vector(s) for s in samples])
    center = np.median(data,axis=0)
    for k in ("angle","return_angle"):
        i=NAMES.index(k)
        angles=np.radians(data[:,i])
        center[i]=np.degrees(np.arctan2(np.sin(angles).mean(),np.cos(angles).mean()))
    return center


def profile(samples):
    if not samples:
        return {}
    center = template(samples)
    mad = np.median(np.abs(subtract(np.stack([vector(s) for s in samples]),center)),axis=0)
    return {name:[round(float(c),2),round(float(m),2)] for name,c,m in zip(NAMES,center,mad)}


def trajectory100(sample):
    """Five coordinates per cue-relative interval. No inferred sub-frame peaks."""
    if not sample.get("path"):
        return None
    t,x,y=np.asarray(sample["path"],float).T
    grid=np.linspace(-200,1600,21)
    if t[0]>grid[0] or t[-1]<grid[-1] or np.diff(t).max()>100:
        return None
    delta=np.diff(np.array([np.interp(grid,t,a) for a in (x,y)]).T,axis=0)
    length=np.linalg.norm(delta,axis=1)
    # Shrink the direction vector for displacements under 30 px.
    return np.c_[delta,length/0.09,delta/np.maximum(length,30)[:,None]].ravel()


def evidence(query,bank,diff,spectrum):
    parts={}
    for name,cols in [("Timing",[0,1,5,8,9]),("Direction",[2,10]),("Span",[3,12]),
                      ("Speed",[4,11]),("Fixation",[6,7])]:
        parts[name]=np.sqrt(np.mean(diff[:,cols]**2,axis=1))
    parts["Spectrum"]=spectrum
    q=trajectory100(query)
    if q is None:
        return None
    templates=[]
    for letter in LETTERS:
        v=[u for s in bank[letter] if (u:=trajectory100(s)) is not None]
        if len(v)<2:
            return None
        templates.append(np.median(v,axis=0))
    scale=np.tile([50,50,550,.45,.45],20)
    parts["Trajectory"]=np.sqrt(np.mean(((templates-q)/scale)**2,axis=1))
    z=np.array([v/max(1e-5,np.median(v)) for v in parts.values()])
    total=z.mean(0)
    order=np.argsort(total)
    return dict(top=LETTERS[order[0]],runner=LETTERS[order[1]],
                scores={LETTERS[i]:round(float(total[i]),5) for i in order},
                alone={k:LETTERS[np.argmin(v)] for k,v in parts.items()},
                without={k:LETTERS[np.argmin(z.sum(0)-z[i])] for i,k in enumerate(parts)})


def predict(query, examples):
    """Compare with all 26 prototypes. Held-out labels never enter this function."""
    bank = {c:[] for c in LETTERS}
    seen=set()
    for letter, sample in examples:
        if sample["key"] == query["key"]:
            raise ValueError("That trial is in the training set. Record a fresh trial.")
        if sample["key"] not in seen:
            bank[letter].append(sample)
            seen.add(sample["key"])
    if min(map(len,bank.values())) < MIN_REPS:
        raise ValueError("Every letter needs at least two usable examples before testing.")
    centers = np.stack([template(bank[k]) for k in LETTERS])
    residuals = np.stack([subtract(vector(s),centers[i]) for i,c in enumerate(LETTERS) for s in bank[c]])
    scale = np.maximum([v[-1] for v in FIELDS], 1.4826*np.median(abs(residuals),axis=0))
    diff = subtract(centers,vector(query))/scale
    # Downweight repeated information from correlated timing and speed features.
    weights = np.array([1,.55,1,1,.45,.65,.6,.8,1,.55,1,.45,.8])
    distances=np.sqrt(np.average(diff**2, axis=1, weights=weights))
    spectral=np.stack([np.mean([s["spectrum"] for s in bank[k]],axis=0) for k in LETTERS])
    spec_distance=np.linalg.norm(spectral-query_vector(query),axis=1)
    distances=.8*distances+.2*spec_distance
    ranking=[dict(id=LETTERS[i],distance=round(float(distances[i]),5)) for i in distances.argsort()]
    best,runner = ranking[:2]
    margin=1-best["distance"]/max(.00001,runner["distance"])
    reason=""
    if best["distance"]>2.5:
        reason="This movement is outside the learned range."
    elif margin<.18 or runner["distance"]-best["distance"]<.12:
        reason="Similar signatures. No reliable separation."
    return dict(model=VERSION,choice=best["id"] if not reason else None,ranking=ranking,
                evidence=evidence(query,bank,diff,spec_distance),
                reason=reason,margin=round(margin,4),examples=len(seen))


def query_vector(query):
    return np.asarray(query["spectrum"])


def simulated(seed, speed=1.0):
    """Test-only unlabeled waveform. Contains no alphabet identity signal."""
    rng=np.random.default_rng(seed)
    points=[]
    for t in np.arange(-400,END,1000/60):
        f=np.clip((t-165*speed)/80,0,1)-np.clip((t-RETURN-190*speed)/70,0,1)
        points.append([float(t),float(300+600*f+rng.normal(0,12)),float(360+rng.normal(0,9))])
    return points
