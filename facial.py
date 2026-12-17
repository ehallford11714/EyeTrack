"""Relative, visible facial movement. These are geometry proxies, never EMG or mood labels."""
import math
import numpy as np

# Offsets relative to calibration, expressed in degrees or percent of eye-corner span.
CHANNELS=[
    ("roll","Head tilt","°",1.5),
    ("turn","Horizontal nose shift","%",2.),
    ("nod","Vertical nose shift","%",2.),
    ("brow_left","Brow height · image left","%",1.),
    ("brow_right","Brow height · image right","%",1.),
    ("lid_left","Lid opening · image left","%",.8),
    ("lid_right","Lid opening · image right","%",.8),
    ("lip_gap","Lip opening","%",1.25),
    ("lip_width","Mouth width","%",1.75),
    ("corner","Mouth corner lift","%",1.),
]
FLOORS=np.array([c[3] for c in CHANNELS])


def measure(p):
    """Compute image-plane roll, then de-roll and scale landmark distances."""
    span=p[263]-p[33]
    length=np.linalg.norm(span)
    if length<45:
        return None
    along=span/length
    down=np.array([-along[1],along[0]])
    center=(p[263]+p[33])/2
    def vertical(a,b):
        return (p[a]-p[b])@down
    nose=p[1]-center
    ratios=[nose@along,nose@down,vertical(159,105),vertical(386,334),
            vertical(145,159),vertical(374,386),vertical(14,13),
            (p[291]-p[61])@along,((p[13]+p[14]-p[61]-p[291])/2)@down]
    values=np.r_[math.degrees(math.atan2(along[1],along[0])),100*np.array(ratios)/length]
    if not np.isfinite(values).all() or abs(values[0])>35 or max(abs(values[1:]))>105:
        return None
    return values.round(4).tolist()


def baseline(rows):
    usable=[r["face"] for r in rows if r.get("face") and r["phase"]=="fit" and
            r["settled"] and r["status"]=="ok"]
    if len(usable)<24:
        return None
    median=np.median(usable,axis=0)
    spread=1.4826*np.median(abs(np.array(usable)-median),axis=0)
    return median,np.maximum(FLOORS,spread*2.5)


def summarize(rows,reference):
    if reference is None or not rows:
        return None
    # Discard frames rejected by the gaze/head motion checks.
    use=[r for r in rows if r.get("face") is not None and r["status"]=="ok"]
    fraction=len(use)/len(rows)
    if fraction<.7 or len(use)<18:
        return None
    base,threshold=reference
    data=np.asarray([r["face"] for r in use])-base
    if data.shape[1]!=len(CHANNELS) or not np.isfinite(data).all():
        return None
    mid=np.median(data,axis=0)
    low,high=np.percentile(data,[10,90],axis=0)
    amp=high-low
    visible=(np.maximum(abs(mid),amp/2)>threshold)
    visible &= (abs(data)>threshold*.7).mean(axis=0)>=.15
    vec=np.r_[np.where(visible,mid,0)/FLOORS,np.where(visible,amp,0)/FLOORS]
    channels=[dict(key=k,name=name,unit=unit,offset=round(float(mid[i]),3),
                   range=round(float(amp[i]),3),threshold=round(float(threshold[i]),3),
                   visible=bool(visible[i])) for i,(k,name,unit,_) in enumerate(CHANNELS)]
    # No raw faces, full landmark meshes or individual appearance templates are retained.
    return dict(version=1,coverage=round(fraction,3),n=len(use),channels=channels,
                vector=np.clip(vec,-5,5).round(4).tolist(),discernible=int(sum(visible)))


def combine(gaze,face,bank,task):
    """Separate experimental reranking, preserving the original decision and its guards."""
    if not face or not face["discernible"]:
        return dict(reason="No clear facial change above calibration variation.",available=False)
    ranking=gaze["ranking"]
    if gaze["choice"] is None:
        return dict(reason="Gaze was uncertain. Facial movement cannot override an unknown.",available=False)
    evidence=[]
    for item in ranking:
        samples=[s["face"]["vector"] for key,s in bank if key==item["id"] and s.get("face")
                 and s["face"].get("version")==face["version"]]
        if len(samples)<2:
            return dict(reason="Collect two face-enabled training trials for every candidate.",available=False)
        delta=np.asarray(face["vector"])-np.median(samples,axis=0)
        evidence.append(float(np.sqrt(np.mean(delta**2))))
    # Represent each channel as distance relative to the candidate median. Keep
    # the gaze channel dominant. This fixed mixing weight is exploratory.
    scale=max(1e-6,float(np.median([x["distance"] for x in ranking])))
    face_scale=max(.5,float(np.median(evidence)))
    scores=[]
    for r,d in zip(ranking,evidence):
        scores.append(dict(id=r["id"],distance=round(.85*r["distance"]/scale+.15*d/face_scale,5)))
    scores.sort(key=lambda a:a["distance"])
    margin=(scores[1]["distance"]-scores[0]["distance"])/max(.00001,scores[1]["distance"])
    accepted=margin>=(.18 if task=="letter" else .13)
    return dict(available=True,choice=scores[0]["id"] if accepted else None,
                margin=round(margin,4),gaze_weight=.85,ranking=scores,
                reason="" if accepted else "Combined candidates were too close.")
