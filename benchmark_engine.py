"""Locked reporting rules for four-way classification and coverage."""
from benchmark_hundred import load,np,Path,sys,json,stats
import trajectory_engine as engine
from benchmark_lift import kernels,trial


def selection(scores):
    sorted_scores=np.sort(scores,axis=2)
    margin=sorted_scores[:,:,3]-sorted_scores[:,:,2]
    hit=scores.argmax(2)==np.arange(4)
    # Report every preregistered coverage level, including full coverage.
    table=[]
    for pct in (100,90,80,70,60,50):
        take=round(hit.size*pct/100)
        index=np.argsort(-margin.flatten(),kind="stable")[:take]
        threshold=float(margin.flatten()[index[-1]])
        table.append(dict(coverage=pct,called=take,correct=int(hit.flatten()[index].sum()),
                          accuracy=round(float(hit.flatten()[index].mean()),5),threshold=round(threshold,6)))
    return table


def evaluate(dataset):
    rng=np.random.default_rng(17)
    group=np.repeat(rng.permutation(90)%5,4)
    folds=[(np.flatnonzero(group!=i),np.flatnonzero(group==i)) for i in range(5)]
    grams=kernels(dataset,folds)
    per={k:trial(grams,folds,[k]) for k in grams}
    avg=np.mean(list(per.values()),axis=0)
    joint=trial(grams,folds)
    report=dict(average=stats(avg.argmax(2)),combined=stats(joint.argmax(2)),coverage=selection(avg))
    report["effects"]={}
    for k in per:
        remaining=(len(per)*avg-per[k])/(len(per)-1)
        report["effects"][k]=dict(alone=stats(per[k].argmax(2)),
                                 gain=stats(avg.argmax(2),remaining.argmax(2)))
    return report


def export(data,destination):
    keys=list(data[0][0])
    out={"families":np.asarray(keys),"mix":np.ones(len(keys),np.float32)}
    y=np.tile(np.eye(4)-.25,(len(data),1))
    for k in keys:
        x=np.asarray([s[k] for reader in data for s in reader],np.float32)
        for field,param in zip(("mean","sd","coef"),engine.fit(x,y)):
            out[k+"_"+field]=param
    np.savez_compressed(destination,**out)


if __name__=="__main__":
    data=load(Path(sys.argv[1]))
    d={}
    for mode in ("full","fixed"):
        sets=[[engine.signatures(t if mode=="full" else t[:250]) for t in reader] for reader in data]
        d[mode]=evaluate(sets)
        if mode=="full":
            export(sets,Path(sys.argv[3]))
        print(mode,d[mode]["average"]["correct"],d[mode]["combined"]["correct"],d[mode]["coverage"],flush=True)
    Path(sys.argv[2]).write_text(json.dumps(d,indent=2),encoding="utf8")
