"""Passive webcam glint and pupil proxies. No refraction or depth inference."""
from collections import Counter
import math
import cv2
import numpy as np

# Image left and image right, independent of the preview mirror.
EYES=((468,33,133,159,145,(33,160,159,158,133,153,145,144)),
      (473,362,263,386,374,(362,385,386,387,263,373,374,380)))
COLUMNS=["ms","left_x","left_y","right_x","right_y","pupil_glint_x","pupil_glint_y",
         "apparent_pupil_change","brightness_change","closed"]
CENTERS=("iris","pupil")
CHECK=[("reference",600,2300),("left",260,1250),("right",940,1250),("center",600,1300),
       ("right",940,1250),("left",260,1250),("center",600,1300)]


def detect(gray,center,radius,lids,axis):
    """Locate a compact highlight and, independently, a dark pupil candidate."""
    diameter=2*radius
    result=dict(diameter=round(diameter,2),reason="small")
    if not 7<=radius<=180:
        return result
    origin=np.floor(center-radius-2).astype(int)
    extent=np.ceil(center+radius+3).astype(int)
    if min(origin)<0 or extent[0]>gray.shape[1] or extent[1]>gray.shape[0]:
        return dict(result,reason="edge")
    tile=gray[origin[1]:extent[1],origin[0]:extent[0]]
    if tile.ndim==3:
        tile=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    c=center-origin
    yy,xx=np.indices(tile.shape,dtype=np.float32)
    rr=((xx-c[0])**2+(yy-c[1])**2)/radius**2
    mask=np.zeros(tile.shape,np.uint8)
    cv2.fillPoly(mask,[np.rint(lids-origin).astype(np.int32)],1)
    inside=(cv2.erode(mask,np.ones((3,3),np.uint8))==1)&(rr<.91**2)
    if inside.sum()<.4*math.pi*radius*radius:
        return dict(result,reason="occluded")
    ring=inside&(rr>.52**2)
    if ring.sum()<20:
        return dict(result,reason="occluded")
    dark=float(np.percentile(tile[inside&(rr<.36**2)],20)) if np.any(inside&(rr<.36**2)) else 255.
    ambient=float(np.median(tile[ring]))
    result.update(brightness=ambient,reason="dim")
    if ambient<12 or ambient>215:
        return dict(result,reason="exposure")
    # Brightness-weighted centroid. Fractional pixel output does not guarantee
    # fractional pixel accuracy. Competing highlights have no stable identity.
    threshold=max(158.,ambient+56.,float(np.max(tile[inside]))-46.)
    binary=(inside&(tile>=threshold)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
    spots=[]
    for k in range(1,n):
        x,y,w,h,area=map(int,stats[k])
        if area<2 or area>max(5,.065*math.pi*radius**2) or max(w,h)>2.4*min(w,h):
            continue
        index=labels==k
        if np.max(rr[index])>.84**2:
            continue
        weights=tile[index].astype(float)-ambient
        spots.append(np.array([np.average(xx[index],weights=weights),np.average(yy[index],weights=weights)]))
    if len(spots)!=1:
        return dict(result,reason="multiple" if len(spots)>1 else "no_spot")
    spot=spots[0]
    normal=np.array([-axis[1],axis[0]])
    def offset(point):
        d=point-spot
        return [float(d@axis)*100/diameter,float(d@normal)*100/diameter]
    result.update(iris=offset(c),reason="ok")
    # Iris landmarks alone cannot estimate pupil diameter. Require a dark,
    # centered, closed and sufficiently resolved component inside the eyelids.
    if radius<10 or ambient-dark<20:
        return result
    pupil=(inside&(tile<dark+.45*(ambient-dark))).astype(np.uint8)
    pupil=cv2.morphologyEx(pupil,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(pupil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    for contour in sorted(contours,key=cv2.contourArea,reverse=True):
        if len(contour)<12 or cv2.contourArea(contour)<15:
            continue
        (x,y),(a,b),_=cv2.fitEllipse(contour)
        if min(a,b)<5 or min(a,b)<.68*max(a,b) or not np.isfinite([x,y,a,b]).all():
            continue
        ratio=math.sqrt(a*b)/diameter
        if not .20<=ratio<=.72 or math.hypot(x-c[0],y-c[1])>radius*.26:
            continue
        if not .75<cv2.contourArea(contour)/(math.pi*a*b/4)<1.18:
            continue
        component=np.zeros_like(pupil)
        cv2.drawContours(component,[contour],0,1,-1)
        if (cv2.dilate(component,np.ones((3,3),np.uint8))&(~inside).astype(np.uint8)).any():
            continue
        result.update(pupil=offset(np.array([x,y])),ratio=ratio)
        break
    return result


def observe(frame,points):
    """Consume an in-memory frame. Return only derived numbers and quality codes."""
    p=np.asarray(points,float)
    if p.shape[0]<478 or not np.isfinite(p[:478,:2]).all():
        return None
    p=p[:,:2]
    inter=p[263]-p[33]
    width=float(np.linalg.norm(inter))
    if width<42:
        return None
    eyes=[]
    for i,a,b,t,bot,indices in EYES:
        d=p[b]-p[a]
        length=float(np.linalg.norm(d))
        if length<14:
            return None
        axis=d/length
        opening=float((p[bot]-p[t])@np.array([-axis[1],axis[0]]))/length
        if opening<.115:
            eyes.append(dict(reason="closed"))
            continue
        radii=np.linalg.norm(p[i+1:i+5]-p[i],axis=1)
        radius=float(np.median(radii))
        if min(radii)<.55*max(radii) or radius>.37*length:
            eyes.append(dict(reason="shape"))
        else:
            eyes.append(detect(frame,p[i],radius,p[list(indices)],axis))
    return dict(eyes=eyes,roll=math.degrees(math.atan2(inter[1],inter[0])),
                span=width,mid=((p[263]+p[33])/2).tolist())


def preview(o):
    if not o:
        return "Optics · center both eyes"
    e=o["eyes"]
    s=sum("iris" in v for v in e)
    n=sum("pupil" in v for v in e)
    size=min(v.get("diameter",0) for v in e)
    hint="hold steady" if s==2 else "move closer" if size<14 else "check glare and focus"
    return f"Glints {s}/2   ·   Pupils {n}/2   ·   Iris {size:.0f} px   ·   {hint}"


def sample(ms,eye):
    return dict(ms=ms,status=eye.status,optic=eye.optic)


def quant(x,digits=3):
    return round(float(x),digits) if x is not None and np.isfinite(x) else None


def stable(rows,key):
    return [r["optic"] for r in rows if r["status"]=="ok" and r.get("optic")
            and all(key in e for e in r["optic"]["eyes"])]


def baseline(rows):
    """Estimate each eye's median offset and noise during a stationary target."""
    ref={}
    for key in CENTERS:
        good=stable(rows,key)
        if len(good)<12 or len(good)<len(rows)*.6:
            continue
        x=np.array([[e[key] for e in o["eyes"]] for o in good])
        median=np.median(x,axis=0)
        sigma=1.4826*np.median(abs(x-median),axis=0)
        ref[key]=median
        ref[key+"_noise"]=float(np.max(sigma))
        if key=="iris":
            ref["size"]=float(np.median([e["diameter"] for o in good for e in o["eyes"]]))
            ref["brightness"]=np.median([[e["brightness"] for e in o["eyes"]] for o in good],axis=0)
            ref["pose"]=np.median([[*o["mid"],o["span"],o["roll"]] for o in good],axis=0)
            ref["frames"]=len(good)
        else:
            ref["ratio"]=np.median([[e["ratio"] for e in o["eyes"]] for o in good],axis=0)
    return ref


def summarize(rows,ref):
    """Reject pose, lighting and binocular disagreements. Missing values stay missing."""
    errors=Counter()
    frames=[]
    values=[]
    counts=[0,0]
    closed_since=None
    blinks=0
    open_before=False
    sizes=[]
    t0=rows[0]["ms"] if rows else 0.
    floor=max(50/max(ref.get("size",1),1),3*ref.get("iris_noise",0))
    last=None
    for r in rows:
        t=r["ms"]-t0
        o=r.get("optic")
        e=o["eyes"] if o else []
        closed=bool(e and all(s["reason"]=="closed" for s in e))
        for i,s in enumerate(e):
            counts[i]+=int("iris" in s)
            if s.get("diameter"):
                sizes.append(s["diameter"])
        if not o or last is not None and t-last>120:
            closed_since=None
            open_before=False
        if closed and open_before and closed_since is None:
            closed_since=t
        if not closed and o:
            if closed_since is not None and r["status"]=="ok" and 55<=t-closed_since<=500:
                blinks+=1
            closed_since=None
            open_before=r["status"]=="ok"
        last=t
        out=[quant(t,2)]+[None]*8+[int(closed)]
        frames.append(out)
        if not o or r["status"]!="ok":
            errors["closed" if closed else "tracking"]+=1
            continue
        if not all("iris" in s for s in e):
            errors[next(s["reason"] for s in e if "iris" not in s)]+=1
            continue
        if "iris" not in ref:
            errors["reference"]+=1
            continue
        x,y,w,roll=ref["pose"]
        if (abs(o["roll"]-roll)>7 or abs(o["span"]/w-1)>.10 or
                np.linalg.norm(np.array(o["mid"])-[x,y])>w*.2):
            errors["pose"]+=1
            continue
        light=np.array([s["brightness"] for s in e])-ref["brightness"]
        out[8]=quant(light.mean())
        if max(abs(light))>22:
            errors["lighting"]+=1
            continue
        iris=np.array([s["iris"] for s in e])-ref["iris"]
        if np.linalg.norm(iris[0]-iris[1])>max(8,2*floor):
            errors["disagreement"]+=1
            continue
        out[1:5]=[quant(z) for z in iris.flatten()]
        values.append(iris.mean(0))
        if "pupil" in ref and all("pupil" in s for s in e):
            pupil=np.array([s["pupil"] for s in e])-ref["pupil"]
            ratio=(np.array([s["ratio"] for s in e])/ref["ratio"]-1)*100
            if np.linalg.norm(pupil[0]-pupil[1])<10 and abs(ratio[0]-ratio[1])<12:
                out[5:7]=[quant(z) for z in pupil.mean(0)]
                out[7]=quant(ratio.mean())
    n=len(rows)
    fraction=len(values)/max(1,n)
    pupils=[z[7] for z in frames if z[7] is not None]
    reason=""
    if not ref:
        reason="No stable reference. A single bright spot must be visible in each eye."
    elif floor>10:
        reason="Reference variation is too high to separate small changes."
    elif fraction<.6 or len(values)<18:
        reason="Too few stable paired reflections."
    excursion=None
    if values:
        a=np.array(values)
        excursion=quant(np.max(np.percentile(a,90,axis=0)-np.percentile(a,10,axis=0)))
    usable=not reason and excursion is not None and excursion>2*floor
    if not reason and not usable:
        reason="Movement was within the reference noise band."
    return dict(version=1,frames=n,valid=len(values),coverage=quant(fraction),available=bool(usable),
                pupil_frames=len(pupils),pupil_change=quant(np.median(pupils)) if len(pupils)>=max(.6*n,18) else None,
                side_counts=counts,blinks=blinks,reason=reason,rejected=dict(errors),
                iris_px=quant(np.median(sizes),1) if sizes else None,reference_n=ref.get("frames",0),
                noise=quant(ref.get("iris_noise")),floor=quant(floor) if ref else None,excursion=excursion,
                columns=COLUMNS,trace=frames)


def check_plan():
    segments=[]
    start=0
    for name,x,duration in CHECK:
        segments.append(dict(phase="opt_ref",name=name,x=x,y=360,start_ms=start,end_ms=start+duration,
                             settle_ms=600))
        start+=duration
    return dict(segments=segments,task="optics",optics=True)


def check(rows):
    """Cross-check horizontal motion on the reversed second sweep."""
    ref=baseline([r for r in rows if r["trial"]==0 and r["settled"]])
    result=summarize(rows,ref)
    targets=[]
    for i,(name,x,duration) in enumerate(CHECK):
        selected=[v for r,v in zip(rows,result["trace"]) if r["trial"]==i and r["settled"]]
        dx=[(v[1]+v[3])/2 for v in selected if v[1] is not None]
        targets.append(dict(name=name,frames=len(dx),offset=quant(np.median(dx))
                            if len(dx)>=max(6,len(selected)*.6) else None))
    result["targets"]=targets
    offsets=[z["offset"] for z in targets]
    passed=False
    if all(v is not None for v in offsets) and result["available"]:
        _,a,b,c,d,e,f=offsets
        limit=result["floor"]
        passed=bool(a*b<0 and a*e>0 and b*d>0 and min(map(abs,(a,b,d,e)))>limit and
                    max(abs(c),abs(f))<=limit and max(abs(a-e),abs(b-d))<=2*limit)
    result["repeatable"]=passed
    if not passed and not result["reason"]:
        result["reason"]="The left and right shifts did not repeat consistently or the center drifted."
    return result


def demo():
    """Deterministic software fixture passed through the same pixel detector."""
    rows=[]
    rng=np.random.default_rng(1)
    for trial,s in enumerate(check_plan()["segments"]):
        for t in np.arange(s["start_ms"],s["end_ms"],1000/30):
            eyes=[]
            for _ in range(2):
                image=np.full((54,54),173,np.uint8)
                cv2.circle(image,(27,27),20,96,-1)
                cv2.circle(image,(27,27),8,26,-1)
                offset=round((s["x"]-600)/68)
                cv2.circle(image,(27+offset,23),2,247,-1)
                image=np.clip(image.astype(float)+rng.normal(0,1.3,image.shape),0,255).astype(np.uint8)
                eye=detect(image,np.array([27.,27.])+rng.normal(0,.16,2),20.,
                           np.array([[3.,9.],[51.,9.],[51.,45.],[3.,45.]]),np.array([1.,0.]))
                eyes.append(eye)
            rows.append(dict(ms=float(t),trial=trial,settled=t-s["start_ms"]>=600,status="ok",
                             optic=dict(eyes=eyes,roll=0.,span=150.,mid=[300.,220.])))
    return dict(check(rows),synthetic=True)


def profile(summary):
    """Time-normalized binocular offset vector for matched optical comparisons."""
    if not summary or not summary.get("available"):
        return None
    bins=np.array_split(np.asarray(summary["trace"],float),8)
    medians=[]
    for block in bins:
        valid=block[np.isfinite(block[:,1])]
        if len(valid)<len(block)*.4:
            return None
        medians.extend(np.median((valid[:,1:3]+valid[:,3:5])/2,axis=0))
    return np.asarray(medians)


def compare(verdict,summary,bank):
    query=profile(summary)
    if query is None:
        return None
    distances=[]
    for r in verdict["ranking"]:
        vectors=[profile(s.get("optics")) for label,s in bank if label==r["id"]]
        vectors=[v for v in vectors if v is not None]
        if len(vectors)<2:
            return None
        distances.append(np.linalg.norm(query-np.median(vectors,axis=0)))
    gaze=np.array([r["distance"] for r in verdict["ranking"]])
    scores=.85*gaze/max(1e-6,np.median(gaze))+.15*np.array(distances)/max(1.,np.median(distances))
    return dict(top=verdict["ranking"][int(np.argmin(scores))]["id"],weight=.15)
