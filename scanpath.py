"""Closed-set, single-reader scanpath matching. No text, page or cue inputs."""
from collections import defaultdict
import csv
import hashlib
import io
import math
import numpy as np
import codec
import sequence

N = 36
VERSION = "jump-spectrum-dtw-1"
MIN_EXAMPLES = 2


def from_csv(source):
    """Project an EyeTrack samples file or ms,x,y CSV to one reading interval."""
    reader = csv.DictReader(io.StringIO(source.lstrip("\ufeff")))
    if not {"ms", "x", "y"}.issubset(reader.fieldnames or []):
        raise ValueError("Choose a CSV with columns ms, x and y in 1200 × 720 coordinates.")
    points = []
    trials = set()
    for row in reader:
        if row.get("phase", "read") != "read":
            continue
        trials.add(row.get("trial"))
        try:
            t = float(row["ms"])
            ok = row.get("status", "ok") == "ok" and row["x"] and row["y"]
            points.append([t, float(row["x"]) if ok else None, float(row["y"]) if ok else None])
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid sample. Use numeric milliseconds and X/Y coordinates.") from exc
        if len(points) > 30000:
            raise ValueError("Choose a single reading interval of at most 30,000 samples.")
    if len(trials) > 1:
        raise ValueError("Choose one reading interval per file.")
    return points


def extract(points):
    """Return a compact gaze path and signal checks independent of the stimulus."""
    if not points:
        raise ValueError("No reading samples found.")
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Only (time, x, y) triples are accepted.")
    times = a[:, 0] - a[0, 0]
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Frame times must increase, with one interval per file.")
    duration = float(times[-1])
    if not 1800 <= duration <= 30000:
        raise ValueError("Use one reading interval between 1.8 and 30 seconds.")
    good = np.all(np.isfinite(a[:, 1:]), axis=1)
    good &= (a[:, 1] >= -120) & (a[:, 1] <= 1320) & (a[:, 2] >= -72) & (a[:, 2] <= 792)
    fps = (len(a)-1)*1000/duration
    coverage = float(np.mean(good))
    if coverage < .65 or fps < 12 or good.sum() < 24:
        raise ValueError("Too few tracked points. Check lighting, face position and camera speed.")
    t = times[good]
    gaps = np.diff(np.r_[0., t, duration])
    if gaps.max() > 750:
        raise ValueError("Tracking gap above 750 ms. Keep both eyes visible.")
    xy = a[good, 1:]
    # Median pooling suppresses isolated landmark jumps. Never use page-dependent
    # fixation thresholds or previously decoded letter coordinates as inputs.
    bins = np.floor(t/110).astype(int)
    unique, idx = np.unique(bins, return_index=True)
    median = np.array([np.median(block, axis=0) for block in np.split(xy, idx[1:])])
    grid = np.linspace(0, duration, N)
    path = np.column_stack([np.interp(grid, (unique+.5)*110, v) for v in median.T])
    if np.linalg.norm(np.ptp(path, axis=0)) < 110:
        raise ValueError("Very little gaze movement. Try reading the full passage again.")
    path = path.round(1)
    key = hashlib.sha256(path.astype("<f8").tobytes()).hexdigest()
    events,jumps=sequence.movements(points)
    return codec.attach({"path":path.tolist(), "key":key, "fps":round(fps,1),"events":events,"jumps":jumps,
            "coverage":round(coverage, 3), "duration":round(duration)},t,xy)


def embedding(path):
    xy = np.asarray(path, dtype=float)/[1200,720]
    # Subtract part of the displacement from center for small calibration offsets.
    pos = xy - .65*(np.median(xy, axis=0)-.5)
    velocity = np.diff(xy, axis=0, prepend=xy[:1])
    return np.column_stack((pos, velocity*.42))


def distance(left, right):
    """Constrained dynamic time warping permits moderate differences in reading speed."""
    cost = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    dp = np.full((N+1,N+1), np.inf)
    dp[0,0] = 0
    for i in range(1,N+1):
        for j in range(max(1,i-7), min(N,i+7)+1):
            dp[i,j] = cost[i-1,j-1] + min(dp[i-1,j-1], dp[i,j-1]+.012, dp[i-1,j]+.012)
    return float(dp[N,N]/N)


def relative_profile(events):
    """Order by progress through a reading. No screen position, layout or text."""
    from trajectory_engine import at_time
    moves=[e for e in events if e.get("jump") and e.get("velocity")]
    if len(moves)<4:
        return None
    angle,span,speed,hold=np.array([[e[k] for k in ("angle","jump","velocity","duration")]
                                    for e in moves],float).T
    a=np.radians(angle)
    amplitude=np.clip(span/max(40,np.median(span)),0,4)
    x,y=np.cos(a)*amplitude,np.sin(a)*amplitude
    cues=np.c_[x,y,x*y/2,x<0,(x<-1)&(y<0),np.log1p(speed/np.median(speed)),np.log1p(hold/200)]
    return np.r_[at_time(cues,np.ones(len(x)),(2,4)),at_time(cues,.25+abs(x),(2,4))]


def relative_ranking(query,examples,labels):
    q=relative_profile(query["events"])
    if q is None:
        return []
    scores=[]
    for k in labels:
        distances=[]
        for label,s in examples:
            if label==k:
                v=relative_profile(s.get("events",[]))
                if v is not None:
                    distances.append(float(np.linalg.norm(v-q)))
        if len(distances)<2:
            return []
        scores.append(dict(id=k,distance=round(sum(sorted(distances)[:2])/2,5)))
    return sorted(scores,key=lambda r:r["distance"])


def predict(query, examples, library=None):
    """The query is produced only by extract. Example labels are opaque IDs."""
    groups = defaultdict(list)
    unique=[]
    seen = set()
    for label, ex in examples:
        if ex["key"] == query["key"]:
            raise ValueError("This gaze path is already in training. Use a new recording.")
        if ex["key"] not in seen:
            groups[label].append((embedding(ex["path"]),np.array(ex["spectrum"]),np.array(ex["jumps"])))
            seen.add(ex["key"])
            unique.append((label,ex))
    candidate = embedding(query["path"])
    ranking = []
    for label, paths in groups.items():
        if len(paths) < MIN_EXAMPLES:
            continue
        # Equal weight for classes irrespective of the total number of examples.
        nearest = sorted(.8*distance(candidate,item)+.04*np.linalg.norm(spec-query["spectrum"])
                         +.045*np.linalg.norm(jumps-query["jumps"])
                         for item,spec,jumps in paths)[:2]
        score=sum(nearest)/2
        entry={"id":label,"path_distance":round(score,5)}
        if library is not None:
            # All learned candidates are scored identically. No test label,
            # display ID or stimulus content is supplied on the query side.
            cost=sequence.hypotheses(query["events"],library[str(label)])["cost"]
            score+=.025*cost
            entry["landing_cost"]=cost
        entry["distance"]=round(score,5)
        ranking.append(entry)
    if len(ranking) < 2:
        raise ValueError("Collect two usable readings each for at least two passages first.")
    ranking.sort(key=lambda item:item["distance"])
    first, second = ranking[:2]
    margin = (second["distance"]-first["distance"])/max(second["distance"], .00001)
    reason = ""
    if sum(query["jumps"][:8])<.1 or len(query["events"])<3:
        reason = "Too few stable fixations or measurable jumps."
    elif first["distance"] > .205:
        reason = "This path is far from the learned examples."
    elif margin < .13 or second["distance"]-first["distance"] < .014:
        reason = "The two closest passages are too similar to call."
    return {"model":VERSION, "choice":None if reason else first["id"], "ranking":ranking,
            "relative":relative_ranking(query,unique,[r["id"] for r in ranking]),
            "margin":round(margin,4), "reason":reason, "examples":len(seen)}


def spectral_ranking(query,examples):
    """Magnitude-only comparison. No phase, explicit positions, layout or absolute times."""
    def vector(s):
        power=np.log1p(abs(codec.dense(s["matrix"]))/100)
        m=np.stack([np.interp(np.linspace(0,1,12),np.linspace(0,1,len(v)),v) for v in power.T])
        return m/max(1e-8,np.linalg.norm(m))
    q=vector(query)
    groups=defaultdict(list)
    for label,signal in examples:
        groups[label].append(float(np.linalg.norm(q-vector(signal))))
    scores=[dict(id=k,distance=round(float(np.mean(sorted(v)[:2])),6)) for k,v in groups.items() if len(v)>=2]
    return sorted(scores,key=lambda r:r["distance"]) if len(scores)>=2 else []


def example():
    """An isolated data set for a reproducible, camera-free interface tour."""
    rng = np.random.default_rng(24)
    def sample(lines):
        points = []
        for ms in range(0,6000,33):
            step = ms/6000*lines
            x = 175+850*int((step%1)*6)/5
            y = 360+(math.floor(step)-(lines-1)/2)*168
            points.append([ms,x+rng.normal(0,30),y+rng.normal(0,22)])
        return extract(points)
    bank = [(n,sample(n)) for n in [1,2,3] for _ in range(3)]
    query = sample(2)
    names={"1":"Clouds move slowly", "2":"Waves break|on the shore", "3":"A robin|sings at|sunrise"}
    return {"mode":"demo","signal":query,"answer":2,"result":predict(query,bank,names),"names":names}
