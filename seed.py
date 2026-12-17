"""One fixed, reproducible signal. The reference goes to the evaluator only."""
import numpy as np
import codec
import sequence
from protocol import layout

REFERENCE_RATE=240
SEED=1
TEXT="THE RIVER|BENDS EAST"
# Nine fixation targets with a regression and a line return.
TARGETS=[0,2,4,6,5,7,9,12,15]


def reference():
    """Generate the continuous-design path on an exact 240 Hz grid."""
    rng=np.random.default_rng(SEED)
    page=layout(TEXT)
    targets=np.array([[page["cells"][i]["x"],page["cells"][i]["y"]] for i in TARGETS],float)
    targets+=rng.normal(0,[7.,5.],targets.shape)
    t=np.arange(721)*1000/REFERENCE_RATE
    xy=np.repeat(targets[:1],len(t),axis=0)
    for i,step in enumerate(np.diff(targets,axis=0)):
        onset=287+i*331+rng.uniform(-38,38)
        duration=32+np.linalg.norm(step)*.035
        u=np.clip((t-onset)/duration,0.,1.)
        xy+=(u**3*(10-15*u+6*u*u))[:,None]*step
    return t,xy


def matrix(keep=3):
    t,truth=reference()
    nth=REFERENCE_RATE//codec.RATE
    return codec.encode(t[::nth],truth[::nth],keep)


def rmse(a,b):
    return round(float(np.sqrt(np.mean(np.sum(np.square(a-b),axis=1)))),4)


def evaluate(code,truth):
    """Compare every decoder on the same 630 never-encoded positions."""
    raw=codec.decode(code)
    native=codec.refine(code)
    src=truth[::8]
    if src.shape!=raw.shape:
        raise ValueError("Wrong reference size")
    hidden=np.arange(len(truth))%8!=0
    methods={}
    configs=[("legacy",raw,30,"linear"),("linear",native,30,"linear"),
             ("60",native,60,"cubic"),("120",native,120,"cubic"),("240",native,240,"cubic")]
    for key,base,rate,method in configs:
        path=codec.interpolate(base,rate,method)
        # Only for scoring, sample piecewise straight lines between output nodes.
        grid=np.arange(len(path))*(REFERENCE_RATE//rate)
        est=np.column_stack([np.interp(np.arange(len(truth)),grid,col) for col in path.T])
        methods[key]=dict(hz=rate,path=path.round(4).tolist(),count=len(path),
                          hidden_rmse=rmse(est[hidden],truth[hidden]),native_rmse=rmse(base,src))
    return methods


def demo(keep=3):
    if type(keep) is not int or keep not in range(1,codec.BINS+1):
        raise ValueError("Choose one to nine frequency bins.")
    t,truth=reference()
    code,_=codec.encode(t[::8],truth[::8],keep)
    outputs=evaluate(code,truth)
    # Estimate fixations only on the native grid. Constructed samples do not
    # increase evidence or change the reported sampling rate.
    native=codec.refine(code)
    events,_=sequence.movements([[k*1000/30,*p] for k,p in enumerate(native)])
    alignment=sequence.hypotheses(events,TEXT)
    return dict(seed=SEED,keep=keep,reference_hz=REFERENCE_RATE,truth=truth.round(4).tolist(),
                methods=outputs,matrix=code,source_hz=30,source_count=91,hidden=630,
                sample_text=TEXT,alignment=alignment,events=events,synthetic=True)


if __name__=="__main__":
    d=demo()
    for name,v in d["methods"].items():
        print(name,v["count"],v["native_rmse"],v["hidden_rmse"])
    print(len(d["events"]),d["alignment"]["sequences"])
