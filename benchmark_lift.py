"""Additional cue families with reader-held-out ablation and order controls.

The model sees signed movement offsets and timing. Printed words, page numbers,
absolute positions and explicit passage lengths are excluded.
"""
from benchmark_hundred import load, np, Path, stats, json, sys
from benchmark_order import local


def describe(raw):
    angle,amp,v,t=raw[:,:4].T
    a=np.radians(angle)
    x,y=amp*np.cos(a),amp*np.sin(a)
    sweep=(x<-10)&(y<0)&(y>-6)
    down=(y<-1)&(y>-6)
    left=x<-abs(y)
    short=left&(x>=-10)
    right=x>abs(y)
    jump=abs(y)>4
    prev=np.r_[False,sweep[:-1]]
    prevback=np.r_[False,short[:-1]]
    nxt=np.r_[sweep[1:],False]
    def position(w):
        return (w.cumsum()-.5*w)/w.sum()
    def steps(z,edges):
        return np.eye(len(edges)+1)[np.searchsorted(edges,z)]
    def joint(first,second):
        return (first[:,:,None]*second[:,None,:]).reshape(len(x),-1)
    def binning(m,p,f):
        u=np.clip(p*m-.5,0,m-1)
        lo=u.astype(int)
        hi=np.minimum(lo+1,m-1)
        weights=np.zeros((m,len(p)))
        weights[lo,np.arange(len(p))]=1-(u-lo)
        weights[hi,np.arange(len(p))]+=u-lo
        return ((weights@f)/np.maximum(1.,weights.sum(1))[:,None]).ravel()
    order=position(np.ones_like(x))
    cycles=position(.025+sweep.astype(float))
    arc=position(np.clip(abs(x),.5,18))
    blended=.5*cycles+.25*order+.25*arc
    def hist(f):
        return np.concatenate([binning(m,blended,f) for m in (5,12,24,40)])
    gx=steps(x,[-22,-19,-15,-10,-5,-1,1,4,8])
    gy=steps(y,[-5,-2.6,-1.1,-.4,.4,1.1,2.6,5])
    vertical=steps(y,[-10,-7,-5,-3,-2,-1.2,-.6,.6,1.2,2,3,5,7,10])
    span=amp/v*1000
    dynamic=np.c_[np.log(v),np.log(amp),np.log(t),np.log(span),np.diff(np.log(t),prepend=np.log(t[0])),
                  steps(t,[100,160,220,350]),steps(v,[50,100,150,200])]
    response=np.c_[prev,nxt,prevback,prev&right,prev&short,nxt&right,nxt&short,
        np.where(prev,x,0),np.where(nxt,x,0),np.where(prevback,x,0),
        np.where(prev,t,0),np.where(nxt,t,0),np.where(prevback,t,0)]
    reset=np.c_[jump,(y>4),(y>7),(y<-4),jump&left,jump&right,
         np.where(jump,x,0),np.where(jump,y,0),np.where(jump,amp,0),np.where(jump,np.log(t),0),
         joint(steps(x,[-8,0,8]),steps(y,[-7,-4,4,7]))]
    phase=np.c_[sweep,short,down,(x<-12),np.maximum(0,-x-10),sweep*y,sweep*np.log(v),
                sweep*t,np.clip(y,-4,4),np.clip(abs(y),0,4),np.sign(x)]
    distance=np.c_[gx,gy]
    return dict(signed_jump_map=hist(joint(gx,gy)),vertical_excursions=hist(vertical),
        resets=hist(reset),sweep_shape=hist(phase),rebound=hist(response),
        speed_timing=hist(dynamic),axis_histograms=hist(distance))


def matrix(a,k):
    return np.array([[s[k] for s in r] for r in a],dtype=np.float32).reshape(-1,len(a[0][0][k]))


def kernels(data,folds):
    keys=list(data[0][0])
    result={k:[] for k in keys}
    for k in keys:
        raw=matrix(data,k)
        for train,test in folds:
            z=raw[train]
            sd=np.maximum(z.std(0),1e-5)
            x=np.clip((raw-z.mean(0))/sd,-4,4)
            gram=(x@x.T)/x.shape[1]
            result[k].append((gram[np.ix_(train,train)],gram[np.ix_(test,train)]))
    return result


def trial(grams,folds,keys=None):
    keys=list(grams) if keys is None else keys
    n=sum(len(test) for _,test in folds)
    out=np.empty((n,4))
    y=np.tile(np.eye(4)-.25,(n//4,1))
    for i,(train,test) in enumerate(folds):
        g=sum(grams[k][i][0] for k in keys)/len(keys)
        cross=sum(grams[k][i][1] for k in keys)/len(keys)
        out[test]=cross@np.linalg.solve(g+.5*np.eye(len(g)),y[train])
    return out.reshape(-1,4,4)


def run(path):
    data=load(path)
    assert len(data)==90
    rng=np.random.default_rng(17)
    group=np.repeat(rng.permutation(90)%5,4)
    folds=[(np.flatnonzero(group!=i),np.flatnonzero(group==i)) for i in range(5)]
    report={}
    for kind in ("full","fixed","spread","shuffled"):
        def select(t):
            if kind=="fixed":
                return t[:250]
            if kind=="spread":
                return t[np.linspace(0,len(t)-1,250).round().astype(int)]
            if kind=="shuffled":
                return rng.permutation(t)
            return t
        readings=[[select(t) for t in person] for person in data]
        maps=[[describe(t) for t in person] for person in readings]
        gram=kernels(maps,folds)
        pred=trial(gram,folds).argmax(2)
        report[kind]=stats(pred)
        print(kind,report[kind]["correct"],flush=True)
        if kind!="full":
            continue
        effects={}
        for k in gram:
            alone=trial(gram,folds,[k]).argmax(2)
            minus=trial(gram,folds,[v for v in gram if v!=k]).argmax(2)
            effects[k]=dict(single=stats(alone),without=stats(minus),contribution=stats(pred,minus))
        report["fields"]=effects
        previous=kernels([[local(t) for t in person] for person in readings],folds)
        old=np.mean([trial(previous,folds,[k]) for k in previous],axis=0)
        report["earlier_ensemble"]=stats(old.argmax(2))
        report["paired_change"]=stats(pred,old.argmax(2))
        new=trial(gram,folds)
        report["blend"]=stats((new+old).argmax(2),old.argmax(2))
        # Same nominal amount of time, with large vertical jumps suppressed.
        def filter_jumps(t):
            return t[abs(t[:,1]*np.sin(np.radians(t[:,0])))<=4]
        clean=[[describe(filter_jumps(t)) for t in person] for person in readings]
        report["without_vertical_resets"]=stats(trial(kernels(clean,folds),folds).argmax(2),pred)
    return report


if __name__=="__main__":
    d=run(Path(sys.argv[1]))
    print({k:v["correct"] for k,v in d.items() if "correct" in v})
    Path(sys.argv[2]).write_text(json.dumps(d,indent=2),encoding="utf8")
