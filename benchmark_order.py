"""Time-local motion features. Inputs contain only angle, amplitude, speed and pause."""
from benchmark_hundred import load, np, Path, stats, json, sys
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist,squareform


def local(raw):
    angle,amp,v,t=raw[:,:4].T
    theta=np.radians(angle)
    x,y=amp*np.cos(theta),amp*np.sin(theta)
    left=x<0
    sweep=(x<-10)&(y<0)&(y>-6)
    retrace=(x<-1)&(x>=-10)
    down=(y<-1)&(y>-6)
    signals=np.column_stack([left,retrace,sweep,down,y>1,(y>4),(y<-5),x>8,
        (y>4)&(x<-2),(x<-10)&(y<-2.6),(x<-10)&(y>-1.1),
        np.clip(x,-25,15),np.clip(y,-5,5),np.clip(amp,0,25),np.log(t),np.log(v),
        np.log(amp),np.log(amp/v),abs(y),np.sign(x)*np.minimum(abs(x),5)])
    # For rare signed jumps, preserve direction and distance jointly.
    def bins(z,edges):
        return np.eye(len(edges)+1)[np.searchsorted(edges,z)]
    horizontal=bins(x,[-23,-20,-16,-10,-5,-2,0,1,2,3,5,8])
    vertical=bins(y,[-5,-2.8,-2,-1.1,-.4,.4,1,2,5])
    joint=(bins(x,[-20,-10,-3,0,3,8])[:,:,None]*bins(y,[-5,-2.5,-1,-.35,.35,1,4])[:,None,:]).reshape(len(x),-1)
    # Parameterize progress in three ways: relative event order, relative
    # travelled distance, or the proportion of leftward return sweeps.
    def position(weight):
        return (weight.cumsum()-.5*weight)/weight.sum()
    order=position(np.ones_like(x))
    length=position(np.clip(abs(x),.5,18))
    returns=position(.025+sweep.astype(float))
    def hist(z,p,bins=(4,10,20)):
        vectors=[]
        for m in bins:
            index=np.clip(p*m-.5,0,m-1)
            left=index.astype(int)
            f=(index-left)[:,None]
            weights=np.zeros((m,len(z)))
            weights[left,np.arange(len(z))]=1-f[:,0]
            weights[np.minimum(left+1,m-1),np.arange(len(z))]+=f[:,0]
            vectors.append(((weights@z)/np.maximum(1.,weights.sum(1))[:,None]).ravel())
        return np.concatenate(vectors)
    def tail(z,n=32):
        return np.r_[z[:n].ravel(),z[-n:].ravel()]
    z=np.c_[signals,horizontal,vertical,joint]
    def sweep_features(mask):
        # Keep the two ends of the stream separate. An end-aligned suffix can
        # expose page formatting, so it is reported independently.
        i=np.flatnonzero(mask)
        if not len(i):
            return np.zeros(2*15*9)
        j=np.maximum(0,i-1)
        k=np.minimum(len(x)-1,i+1)
        q=np.column_stack([x[i],y[i],amp[i],v[i],t[i],t[j],x[k],y[k],np.diff(i,prepend=i[0])])
        if len(q)<15:
            q=np.pad(q,((0,15-len(q)),(0,0)),mode="edge")
        return tail(q,15)
    return dict(progress=hist(z,order),travel=hist(z,length),cycles=hist(z,returns),
                sweeps=np.r_[sweep_features(sweep),sweep_features(x<-12)],
                ends=tail(signals),joint=hist(joint,order,(3,6,12,24,48)),
                direction=hist(signals,order,(5,15,30)),
                vertical=hist(vertical,order,(5,10,20,40)),
                short=hist(z,order,(2,4,7)),long=hist(z,order,(18,35,64)))


def predictions(x):
    # Raw Gram matrices use no population fit. Center and normalize each
    # feature on training readers only. Scale ridge by training sample count.
    y=np.tile(np.eye(4)-.25,(len(x)-1,1))
    output=[]
    for i in range(len(x)):
        z=np.delete(x,i,0).reshape(len(y),-1)
        mean=z.mean(0)
        scale=np.maximum(z.std(0),1e-5)
        q=np.clip((x[i]-mean)/scale,-4,4)
        z=np.clip((z-mean)/scale,-4,4)
        gram=z@z.T/z.shape[1]
        cross=q@z.T/z.shape[1]
        output.append(cross@np.linalg.solve(gram+.5*np.eye(len(z)),y))
    return np.array(output)


def run(path):
    data=load(path)
    report={}
    for condition in ("fixed","full"):
        sets=[[local(t[:250] if condition=="fixed" else t) for t in group] for group in data]
        outputs={}
        for k in sets[0][0]:
            x=np.array([[s[k] for s in group] for group in sets],dtype=np.float32)
            outputs[k]=predictions(x)
        outputs["ensemble"]=np.mean(list(outputs.values()),axis=0)
        report[condition]={k:stats(s.argmax(2)) for k,s in outputs.items()}
        print(condition,{k:v["correct"] for k,v in report[condition].items()},flush=True)
    return report


if __name__=="__main__":
    report=run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2),encoding="utf8")
