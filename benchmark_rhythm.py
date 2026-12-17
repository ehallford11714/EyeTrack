from benchmark_engine import *
from rhythm import profiles

def assess(data):
    group=np.repeat(np.random.default_rng(17).permutation(90)%5,4)
    folds=[(np.flatnonzero(group!=i),np.flatnonzero(group==i)) for i in range(5)]
    grams=kernels(data,folds)
    per={k:trial(grams,folds,[k]) for k in grams}
    per["timed"]=trial(grams,folds,[k for k in grams if k not in ("extent","stage_counts")])
    per["joint"]=trial(grams,folds)
    per["mean"]=np.mean([per[k] for k in grams],0)
    for k,s in per.items():
        print(k,stats(s.argmax(2))["correct"],flush=True)
    return {k:stats(s.argmax(2)) for k,s in per.items()}

if __name__=="__main__":
    d=load(Path(sys.argv[1]))
    a=[[profiles(r) for r in person] for person in d]
    report=assess(a)
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2))
