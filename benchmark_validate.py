"""Nested reader folds. Freeze the model and cutoff before seeing each outer fold."""
from benchmark_engine import load, np, Path, sys, json, stats, engine, kernels, trial


def splits(readers,n,seed):
    groups=np.random.default_rng(seed).permutation(len(readers))%n
    def indices(g):
        return (readers[g,None]*4+np.arange(4)).ravel()
    return [(indices(groups!=i),indices(groups==i)) for i in range(n)]


def scores(data,folds):
    gram=kernels(data,folds)
    return trial(gram,folds).reshape(-1,4)


def margins(s):
    z=np.sort(s,axis=1)
    return z[:,-1]-z[:,-2]


def calibrated(data,folds):
    # Unlabeled quantiles of out-of-fold margins on *training readers only*.
    return float(np.quantile(margins(scores(data,folds)),.35))


def selective(s,accept):
    hit=(s.argmax(1)==np.tile(np.arange(4),len(s)//4))&accept
    i=np.random.default_rng(1).integers(0,90,(5000,90))
    h=hit.reshape(-1,4)[i].sum((1,2))
    n=accept.reshape(-1,4)[i].sum((1,2))
    return dict(correct=int(hit.sum()),called=int(accept.sum()),total=len(hit),
                accuracy=round(float(hit.mean()/accept.mean()),5) if accept.any() else None,
                coverage=round(float(accept.mean()),5),ci=np.quantile(h/np.maximum(1,n),[.025,.975]).round(5).tolist(),
                by_class=[dict(called=int(c.sum()),correct=int(a.sum())) for c,a in
                          zip(accept.reshape(-1,4).T,hit.reshape(-1,4).T)])


def evaluate(data):
    assert len(data)==90
    folds=splits(np.arange(90),5,17)
    gram=kernels(data,folds)
    s=trial(gram,folds).reshape(-1,4)
    cuts=np.zeros(len(s))
    for i,(train,test) in enumerate(folds):
        sub=[data[j] for j in np.unique(train//4)]
        cuts[test]=calibrated(sub,splits(np.arange(len(sub)),4,101+i))
    p=s.argmax(1).reshape(-1,4)
    effects={}
    for k in gram:
        without=trial(gram,folds,[g for g in gram if g!=k]).argmax(2)
        effects[k]=stats(p,without)
    return dict(all=stats(p),selective=selective(s,margins(s)>=cuts),effects=effects,
                thresholds=np.unique(cuts).tolist(),cutoff=float(np.quantile(margins(s),.35)))


def export(data,path,cutoff):
    # Equal-weight kernel sum is a linear ridge model in concatenated coordinates.
    keys=list(data[0][0])
    out=dict(families=np.asarray(keys),cutoff=cutoff)
    y=np.tile(np.eye(4)-.25,(len(data),1))
    z={}
    for k in keys:
        x=np.asarray([s[k] for reader in data for s in reader],np.float32)
        out[k+"_mean"]=x.mean(0)
        out[k+"_sd"]=np.maximum(x.std(0),1e-5)
        z[k]=np.clip((x-out[k+"_mean"])/out[k+"_sd"],-4,4)
    g=sum(x@x.T/x.shape[1] for x in z.values())/len(keys)
    dual=np.linalg.solve(g+.5*np.eye(len(g)),y)
    for k,x in z.items():
        out[k+"_coef"]=(x.T@dual/x.shape[1]).astype(np.float32)
    out["mix"]=np.ones(len(keys),np.float32)
    np.savez_compressed(path,**out)


if __name__=="__main__":
    data=load(Path(sys.argv[1]))
    report={}
    rng=np.random.default_rng(171)
    for mode in ("full","fixed","shuffled"):
        def convert(x):
            return engine.signatures(x if mode=="full" else x[:250] if mode=="fixed" else rng.permutation(x))
        sets=[[convert(t) for t in reader] for reader in data]
        if mode=="shuffled":
            s=scores(sets,splits(np.arange(90),5,17))
            report[mode]=dict(all=stats(s.argmax(1).reshape(-1,4)))
        else:
            report[mode]=evaluate(sets)
        if mode=="full":
            export(sets,Path(sys.argv[3]),report[mode]["cutoff"])
        print(mode,report[mode]["all"]["correct"],report[mode].get("selective"),flush=True)
        Path(sys.argv[2]).write_text(json.dumps(report,indent=2),encoding="utf8")
