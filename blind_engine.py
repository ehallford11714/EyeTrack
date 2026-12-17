"""Prediction boundary for the webcam study. No display or journal imports."""
import hashlib
import json
import numpy as np
import motion
import zero
from trajectory_engine import at_time

VERSION="blind-motion-1"


def freeze(stream):
    """Score a new stream without a candidate library, page, label or word count."""
    stream=np.asarray(stream,float)
    motion.features(stream)
    result=zero.predict(stream,details=False)
    record={key:result[key] for key in ("model","text","baseline","shuffled")}
    record["engine"]=VERSION
    record["digest"]=digest(record,stream)
    return record


def digest(record,stream):
    # Recompute from the archived stream, excluding subsequent grading.
    subset={k:record[k] for k in ("engine","model","text","baseline","shuffled")}
    data=json.dumps(subset,sort_keys=True).encode()+np.asarray(stream,"<f8").tobytes()
    return hashlib.sha256(data).hexdigest()


def representation(stream):
    """Ordered relative motion, never integrated into landing locations."""
    f=motion.features(stream)
    dx,dy=f[:,0],f[:,1]
    extent=np.exp(f[:,2]).clip(.15,3)
    arc=np.clip(np.abs(dx)*extent,.1,3)
    direction=np.c_[dx,dy,dx*extent,dy*extent,dx*dy,dx<-.7,(dx<-.6)&(dy<0)]
    pairs=np.c_[dx[:-1]*dx[1:],dy[:-1]*dy[1:],dx[:-1]*dy[1:],
                (dx[:-1]<-.7)&(dx[1:]>.7)]
    return np.r_[at_time(direction,np.ones(len(f)),(1,2,4)),
                 at_time(direction,arc,(2,4)),at_time(f[:,2:],arc,(1,2,4)),
                 at_time(pairs,np.ones(len(pairs)),(1,2)),np.log(len(f))]


def distances(q,x,y):
    """Return 10 distances to balanced prototypes with training-only scaling."""
    x=np.asarray(x,float)
    y=np.asarray(y,int)
    if len(x)!=80 or not np.array_equal(np.bincount(y,minlength=10),np.full(10,8)):
        raise ValueError("An incomplete reference set cannot be scored.")
    scale=np.maximum(.15,x.std(axis=0))
    centers=np.stack([x[y==c].mean(0) for c in range(10)])
    return np.mean(np.minimum(4,np.abs((centers-q)/scale))**2,axis=1)


def scores(stream,training):
    """Known-library comparison. Labels belong only to the training bank."""
    x=np.array([v for _,v in training])
    y=[k for k,_ in training]
    q=representation(stream)
    shuffled=representation(np.random.default_rng(1).permutation(stream))
    return dict(ordered=distances(q,x,y).tolist(),shuffled=distances(shuffled,x,y).tolist(),
                count=distances(q[-1:],x[:,-1:],y).tolist())
