"""100 movement-only summaries. Compare known texts across held-out readers."""
from benchmark_motion import SHA256,Path,hashlib,csv,defaultdict,np,sys,json
from benchmark_axes import axes
import itertools
from scipy.spatial.distance import cdist


def load(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Expected pinned SB-SAT CSV.")
    trials=defaultdict(lambda:defaultdict(list))
    with path.open(encoding="utf-8",errors="replace",newline="") as f:
        for r in csv.DictReader(f):
            if r["type"]!="reading" or r["PREVIOUS_SAC_CONTAINS_BLINK"]!="false":
                continue
            try:
                a,x,v,t,p=map(float,[r[k] for k in ("PREVIOUS_SAC_ANGLE","PREVIOUS_SAC_AMPLITUDE",
                    "PREVIOUS_SAC_AVG_VELOCITY","CURRENT_FIX_DURATION","CURRENT_FIX_PUPIL")])
            except ValueError:
                continue
            if min(x,v,t,p)>0 and np.isfinite([a,x,v,t,p]).all():
                trials[r["RECORDING_SESSION_LABEL"]][r["book_name"]].append([a,x,v,t,p])
    return [[np.asarray(d[b]) for b in sorted(d)] for d in trials.values() if len(d)==4 and min(map(len,d.values()))>=250]


def features(raw):
    a,x,v,t=raw[:,:4].T
    r=np.radians(a)
    dx=x*np.cos(r)
    dy=x*np.sin(r)
    span=1000*x/v
    rows={}
    def add(group,names,array):
        assert len(names)==len(array)==10
        for name,val in zip(names,array):
            rows[(group,name)]=float(val)
    def hist(group,unit,arr,edges):
        counts=np.histogram(arr,[-np.inf,*edges,np.inf])[0]/len(arr)
        labels=[f"{unit} below {edges[0]}"]+[f"{unit} {a} to {b}" for a,b in zip(edges,edges[1:])]+[f"{unit} at least {edges[-1]}"]
        add(group,labels,counts)
    hist("Horizontal","Signed degrees",dx,[-19,-10,-4,-1,0,1,2,3,5])
    hist("Vertical","Signed degrees",dy,[-2,-1,-.5,-.25,-.1,.1,.25,.5,1])
    hist("Amplitude","Degrees",x,[.5,1,1.5,2,2.5,3.5,5,9,18])
    hist("Speed","Degrees/s",v,[35,50,65,80,95,115,140,180,220])
    hist("Movement span","Estimated ms",span,[12,16,20,24,28,32,40,55,80])
    hist("Pause","Hold ms",t,[80,110,135,160,185,215,250,300,400])
    def median(v):
        return np.median(v) if len(v) else 0.
    def corr(a,b):
        aa=a-a.mean()
        bb=b-b.mean()
        return (aa@bb)/max(1e-12,np.linalg.norm(aa)*np.linalg.norm(bb))
    forward=(dx>abs(dy))
    left=dx<-abs(dy)
    back=left&(dx>-10)
    sweep=left&(dx<=-10)
    for group,mask in (("Retracing",back),("Return sweeps",sweep)):
        i=np.flatnonzero(mask)
        inner=i[(i>0)&(i<len(x)-1)]
        add(group,["Fraction","Median amplitude","Median vertical component","Median speed","Median movement span",
                   "Median hold before","Median hold after","Median recurrence gap","Forward rebound","Median rebound size"],
            [mask.mean(),median(x[i]),median(dy[i]),median(v[i]),median(span[i]),median(t[inner-1]),median(t[i]),
             median(np.diff(i)),forward[inner+1].sum()/max(1,len(inner)),median(dx[inner+1])])
    names=["X","Y","Speed","Amplitude","Pause"]
    add("Serial dependence",[f"{k}, lag {lag}" for k in names for lag in (1,2)],
        [corr(z[lag:],z[:-lag]) for z in (dx,dy,np.log(v),np.log(x),np.log(t)) for lag in (1,2)])
    add("Coupling",["Amplitude and speed","Amplitude and pause","Speed and pause","Amplitude and next pause",
                    "Pause and next amplitude","Opposing X pair","Forward triple","Forward then back then forward",
                    "Vertical dominance","Long forward after reversal"],
        [corr(x,v),corr(x,t),corr(v,t),corr(x[:-1],t[1:]),corr(t[:-1],x[1:]),
         np.mean(dx[:-1]*dx[1:]<0),np.mean(forward[:-2]&forward[1:-1]&forward[2:]),
         np.mean(forward[:-2]&left[1:-1]&forward[2:]),np.mean(abs(dy)>abs(dx)),np.mean(left[:-1]&(dx[1:]>4))])
    assert len(rows)==100 and np.isfinite(list(rows.values())).all()
    return rows


def standardize(x,y):
    m=x.mean(0)
    sd=np.maximum(x.std(0),1e-6)
    return np.clip((x-m)/sd,-5,5),np.clip((y-m)/sd,-5,5)


def predictions(train,test,y):
    """Fixed regularization values. Do not choose using test performance."""
    z,x=standardize(train,test)
    w=np.linalg.solve(z.T@z+len(z)*.25*np.eye(z.shape[1]),z.T@y)
    linear=x@w
    c=cdist(x,z,metric="sqeuclidean")/z.shape[1]
    radial=np.exp(-c)@y
    centers=y.T@z/y.sum(0)[:,None]
    nearest=-cdist(x,centers,metric="sqeuclidean")
    return linear,radial,nearest


def evaluate(x):
    n=len(x)
    y=np.tile(np.eye(4),(n-1,1))
    pred=[]
    for i in range(n):
        outputs=predictions(np.delete(x,i,axis=0).reshape(len(y),-1),x[i],y)
        pred.append(np.argmax(outputs,axis=2))
    return np.array(pred).transpose(1,0,2)


def stats(pred,base=None):
    correct=pred==np.arange(4)
    rng=np.random.default_rng(1)
    idx=rng.integers(0,len(pred),(5000,len(pred)))
    conf=np.zeros((4,4),int)
    for row in pred:
        conf[np.arange(4),row]+=1
    def interval(a):
        return np.quantile(a[idx].mean((1,2)),[.025,.975]).round(5).tolist()
    o=dict(correct=int(correct.sum()),n=correct.size,accuracy=round(float(correct.mean()),5),
           ci=interval(correct),confusion=conf.tolist())
    if base is not None:
        delta=correct.astype(float)-(base==np.arange(4))
        o.update(delta=round(float(delta.mean()),5),delta_ci=interval(delta))
    return o


def single(x,names):
    pred=[]
    for i in range(len(x)):
        centers=np.delete(x,i,axis=0).mean(axis=0)
        pred.append(np.abs(x[i,:,None,:]-centers[None,:,:]).argmin(1))
    pred=np.array(pred)
    good=pred==np.arange(4)[None,:,None]
    # Rank by accuracy for exploration. This ordering never enters a fitted model.
    return [dict(index=j+1,group=g,feature=k,correct=int(good[:,:,j].sum()),n=len(x)*4,
                 accuracy=round(float(good[:,:,j].mean()),5)) for j,(g,k) in enumerate(names)]


def run(path):
    data=load(path)
    results={"readers":len(data),"labels":["dickens","flytrap","genome","northpole"],"models":{}}
    def compare(name,x,base=None):
        output=evaluate(x)
        for p,kind in zip(output,("ridge","radial","centroid")):
            results["models"][name+"_"+kind]=stats(p,base)
        return output[0]
    fixed=[[t[:250] for t in reader] for reader in data]
    base=np.array([[np.concatenate(axes(t)[:3]) for t in reader] for reader in fixed])
    names=list(features(fixed[0][0]))
    def matrix(data):
        return np.array([[list(features(t).values()) for t in reader] for reader in data])
    def chunks(data):
        # Preserve coarse local order without coordinates, timing totals or page IDs.
        return np.array([[np.concatenate([list(features(z).values()) for z in np.array_split(t,5)])
                         for t in reader] for reader in data])
    def original(x):
        y=np.tile(np.eye(4),(len(x)-1,1))
        outcomes=[]
        for i in range(len(x)):
            z=np.delete(x,i,axis=0).reshape(len(y),-1)
            sd=np.maximum(z.std(0),1e-6)
            q=(x[i]-z.mean(0))/sd
            z=(z-z.mean(0))/sd
            out=q@np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@y)
            outcomes.append(out.argmax(1))
        return np.array(outcomes)
    baseline=original(base)
    results["original"]=stats(baseline)
    assert results["original"]["correct"]==115
    a=matrix(fixed)
    results["features"]=single(a,names)
    compare("fixed100",a,baseline)
    joint=np.concatenate([base,a],axis=-1)
    joint_pred=compare("fixed_plus100",joint,baseline)
    compare("fixed_ordered",chunks(fixed),baseline)
    compare("full100",matrix(data),baseline)
    compare("full_ordered",chunks(data),baseline)
    blocks=[]
    for j in range(10):
        without=evaluate(np.delete(joint,base.shape[-1]+np.arange(j*10,j*10+10),axis=-1))[0]
        blocks.append(dict(name=names[j*10][0],without=stats(without),contribution=stats(joint_pred,without)))
    results["ablation"]=blocks
    # Negative control: randomly permute the four training labels within readers.
    rng=np.random.default_rng(71)
    shuffled=np.array([z[rng.permutation(4)] for z in joint])
    results["shuffled"]=stats(evaluate(shuffled)[0])
    return results


if __name__=="__main__":
    results=run(Path(sys.argv[1]))
    print({k:v["correct"] for k,v in results["models"].items()})
    print("baseline",results["original"],"shuffle",results["shuffled"])
    Path(sys.argv[2]).write_text(json.dumps(results,indent=2),encoding="utf8")
