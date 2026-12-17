"""Reading identification from angular movements. No initial gaze location or text.

Treat each document independently. No cross-test assignment or known page count.
"""
import csv
import io
import numpy as np
from scipy.special import ndtr

LABELS=("Dickens","Flytrap","Genome","North Pole")


def parse_csv(text):
    reader=csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fields=("angle_deg","amplitude_deg","speed_deg_s","hold_ms")
    if not set(fields).issubset(reader.fieldnames or []):
        raise ValueError("Use angle_deg, amplitude_deg, speed_deg_s and hold_ms in chronological order.")
    try:
        rows=np.array([[float(row[k]) for k in fields] for row in reader])
    except (ValueError,TypeError) as e:
        raise ValueError("Each movement needs four numeric measurements.") from e
    if not 250<=len(rows)<=5000 or not np.isfinite(rows).all() or (rows[:,1:]<=0).any():
        raise ValueError("Supply 250–5,000 valid angular movements with positive size, speed and hold.")
    if (np.abs(rows[:,0])>180).any() or rows[:,1].max()>90:
        raise ValueError("Check units. Angles must be signed degrees, not screen positions.")
    return rows


def coords(raw):
    angle,amp,v,t=raw[:,:4].T
    a=np.radians(angle)
    x=amp*np.cos(a)
    y=amp*np.sin(a)
    return x,y,amp,v,t


def at_time(z,weight,resolutions):
    progress=(np.cumsum(weight)-.5*weight)/np.sum(weight)
    result=[]
    for bins in resolutions:
        pos=np.clip(progress*bins-.5,0,bins-1)
        lo=pos.astype(int)
        f=pos-lo
        w=np.zeros((bins,len(z)),np.float32)
        w[lo,np.arange(len(z))]=1-f
        w[np.minimum(lo+1,bins-1),np.arange(len(z))]+=f
        result.append(((w@z)/np.maximum(1,w.sum(1))[:,None]).ravel())
    return np.concatenate(result)


def soft(x,edges,width):
    p=ndtr((x[:,None]-np.asarray(edges))/width)
    return -np.diff(p,axis=1,prepend=1.,append=0.)


def signatures(raw):
    x,y,amp,v,t=coords(raw)
    movement=np.ones_like(x)
    # Use a smooth return detector rather than a brittle threshold.
    arc=np.clip(abs(x),.25,20)
    sweep=ndtr((-x-12)/2.4)*ndtr((.4-y)/.65)*ndtr((y+5)/1.)
    progress=.5*arc/arc.mean()+.5*(sweep+.024)/(.024+sweep.mean())
    horizontal=soft(x,[-23,-21,-19,-14,-8,-3,0,1.5,3,5,9],.65)
    vertical=soft(y,[-6,-3,-2.25,-1.55,-.8,-.3,.3,.8,1.55,3,6],.24)
    hx=soft(x,[-22,-19,-13,-5,-1,1,4,9],.9)
    vy=soft(y,[-5,-2.5,-1.1,-.4,.4,1.1,3],.3)
    joint=(hx[:,:,None]*vy[:,None,:]).reshape(len(x),-1)
    f=np.c_[horizontal,vertical,np.clip(x,-25,15),np.clip(y,-6,6),amp,np.log(v),np.log(t),
            np.sign(x),sweep,abs(y),np.sign(y)]
    # Distinctive pairs include a return followed by a small correction, or
    # a vertical jump followed by resumed forward motion.
    orient=np.c_[sweep,(x<0)&(x>-10),x>3,(x>0)&(x<=3),y>2,y<-2,np.abs(y)>5]
    pairs=(orient[:,:,None]*np.vstack([orient[1:],np.zeros(7)])[...,None,:]).reshape(len(x),-1)
    movement_seq=np.c_[np.log(t),np.log(v),np.log(amp/v),np.log(amp),
        np.sign(x)*np.log1p(abs(x)),np.sign(y)*np.log1p(abs(y))]
    z=(movement_seq-np.median(movement_seq,0))/np.maximum(.1,np.std(movement_seq,0))
    # Remove each reader's mean rate before comparing local tempo.
    tempo=np.c_[z,abs(z),np.diff(z,axis=0,prepend=z[:1]),np.maximum(0,z-1)]
    dist=np.cumsum(np.clip(x,-8,10))
    advance=np.maximum(0,np.diff(np.maximum.accumulate(dist),prepend=0))
    forward=.25+advance+np.maximum(x,0)*.18
    idx=np.where((x<-11)&(y<=.5)&(y>-5))[0]
    segments=np.split(np.arange(len(x)),idx)
    rows=[]
    for s in segments:
        if not len(s):
            continue
        j=s[0]
        r=s[1:] if len(s)>1 else s
        rows.append(np.r_[x[j],y[j],v[j],t[j],np.log(len(s)),t[s].sum(),np.sum(x[r]),
            np.sum(abs(x[r])),np.sum(y[r]),np.median(amp[r]),np.mean(x[r]<0),np.mean(t[r]),
            x[r[0]],y[r[0]],x[r[-1]],y[r[-1]],np.std(y[s]),np.min(x[r]),np.max(x[r])])
    lines=np.array(rows)
    return {
        "joint_sweeps":at_time(joint,sweep+.024,(4,8,16,28)),
        "joint_arc":at_time(joint,arc,(4,8,16,28)),
        "joint_event":at_time(joint,movement,(4,8,16,28)),
        "local_direction":at_time(f,progress,(5,10,20,40)),
        "forward_progress":at_time(np.c_[f,joint],forward,(5,10,20)),
        "motion_pairs":at_time(pairs,progress,(5,10,20)),
        "relative_tempo":at_time(tempo,progress,(4,8,16,28)),
        "between_sweeps":at_time(lines,np.ones(len(lines)),(6,12,24)),
        "sweep_profile":at_time(f,sweep+.025,(3,6,12,24,48)),
        "fine_progress":at_time(f,arc,(16,32,64)),
    }


def fit(x,y,alpha=.5):
    mean=x.mean(0)
    sd=np.maximum(x.std(0),1e-5)
    z=np.clip((x-mean)/sd,-4,4)
    reg=alpha*z.shape[1]
    weights=z.T@np.linalg.solve(z@z.T+reg*np.eye(len(y)),y)
    return mean,sd,weights.astype(np.float32)


def apply(x,parameters):
    mean,sd,w=parameters
    return np.clip((x-mean)/sd,-4,4)@w


def predict(model,rows):
    features=signatures(rows)
    with np.load(model,allow_pickle=False) as file:
        families=list(file["families"])
        scores=np.stack([apply(features[k].astype(np.float32),[file[k+"_"+f] for f in ("mean","sd","coef")])
                         for k in families])
        weights=file["mix"]
        cutoff=float(file["cutoff"]) if "cutoff" in file else None
    combined=np.average(scores,axis=0,weights=weights)
    ordered=np.argsort(-combined)
    first,second=ordered[:2]
    margin=float(combined[first]-combined[second])
    return dict(n=len(rows),labels=list(LABELS),top=LABELS[first],cutoff=cutoff,
                accepted=bool(cutoff is not None and margin>=cutoff),
                scores=combined.round(6).tolist(),margin=round(float(combined[first]-combined[second]),6),
                support=[dict(name=str(k),contribution=round(float(w*(s[first]-s[second])/weights.sum()),6))
                         for k,w,s in zip(families,weights,scores)])
