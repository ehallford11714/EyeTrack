"""Exploratory A-Z classifier. Derived views are never added to the trial journal."""
from collections import Counter
import hashlib
import json
import secrets
import numpy as np
from scipy.special import logsumexp
import alphabet as az

VERSION="az-augmented-1"
COPIES=16
WEIGHTS=np.array([1,.55,1,1,.45,.65,.6,.8,1,.55,1,.45,.8])
SCALE=np.array([f[-1] for f in az.FIELDS],float)


def identity(bank):
    pairs=sorted((c,s["key"]) for c,s in bank)
    if {c for c,k in pairs}!=set(az.LETTERS):
        raise ValueError("Collect at least one usable real recording for every letter.")
    if len({k for c,k in pairs})!=len(pairs):
        raise ValueError("Duplicate training recordings cannot seed this test.")
    payload=json.dumps([VERSION,COPIES,pairs],separators=(",",":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def views(source,count=COPIES,stress=False):
    """Perturb observed samples. Keep cue times, missing spans and sample order."""
    seed=("stress-1/" if stress else "train-1/")+source["key"]
    rng=np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:16],16))
    path=np.asarray(source["path"],float)
    time,xy=path[:,0],path[:,1:]
    pivot=np.median(xy,axis=0)
    frame=np.median(np.diff(time))
    seen={source["key"]}
    strength=1.65 if stress else 1.
    for _ in range(8*count):
        # Smooth deviations in timing inside each leg, pinned at the cues.
        shifts=rng.uniform(-.55,.55,2)*frame*strength
        dt=np.interp(time,[-400,0,240,az.RETURN,az.RETURN+240,az.END],
                     [0,0,shifts[0],0,shifts[1],0])
        rot=np.deg2rad(rng.uniform(-1.5,1.5)*strength)
        c,s=np.cos(rot),np.sin(rot)
        scale=1+rng.uniform(-.035,.035)*strength
        loc=(xy-pivot)@np.array([[c,s],[-s,c]])*scale+pivot
        loc+=rng.uniform(-12,12,2)*strength
        sd=np.clip(source["features"]["scatter"]*.12,1,6)
        loc+=rng.normal(0,sd*strength,loc.shape)
        candidate=np.column_stack((time+dt,loc))
        if stress:
            # A dropped frame is outside the training perturbation family.
            candidate=np.delete(candidate,rng.integers(3,len(candidate)-3),axis=0)
        try:
            sample=az.extract(candidate)
        except ValueError:
            continue
        if sample["key"] in seen:
            continue
        seen.add(sample["key"])
        yield sample
        if len(seen)==1+count:
            break


class Model:
    def __init__(self,bank):
        self.bank_id=identity(bank)
        self.keys={s["key"] for _,s in bank}
        self.parents=len(self.keys)
        self.labels=[]
        self.generated=0
        templates=[]
        spectra=[]
        for c,source in sorted(bank,key=lambda row:(row[0],row[1]["key"])):
            family=[source]
            for sample in views(source):
                if sample["key"] not in self.keys:
                    family.append(sample)
                    self.keys.add(sample["key"])
            self.generated+=len(family)-1
            self.labels.append(c)
            templates.append(np.stack([az.vector(v) for v in family]))
            spectra.append(np.stack([v["spectrum"] for v in family]))
        self.templates=templates
        self.spectra=spectra

    def predict(self,query):
        """A held-out observation enters alone. Every candidate competes every time."""
        if query["key"] in self.keys:
            raise ValueError("This signal overlaps with training. Record a new trial.")
        vals=az.vector(query)
        spec=az.query_vector(query)
        groups={c:[] for c in az.LETTERS}
        for c,x,s in zip(self.labels,self.templates,self.spectra):
            err=az.subtract(x,vals)/SCALE
            r=.8*np.sqrt(np.average(err**2,axis=1,weights=WEIGHTS))+.2*np.linalg.norm(s-spec,axis=1)
            # Soft minimum with equal mass per real parent. The control uses
            # the same metric, training parents and query, with no derived views.
            temp=.18
            mixed=-temp*(logsumexp(-r/temp)-np.log(len(r)))
            groups[c].append((mixed,r[0]))
        d=np.stack([np.mean(groups[c],axis=0) for c in az.LETTERS])
        order=np.argsort(d[:,0],kind="stable")
        baseline=az.LETTERS[int(np.argmin(d[:,1]))]
        ranking=[dict(id=az.LETTERS[i],distance=round(float(d[i,0]),6)) for i in order]
        first,second=order[:2]
        margin=float((d[second,0]-d[first,0])/max(1e-6,d[second,0]))
        return dict(model=VERSION,bank_id=self.bank_id,examples=self.parents,generated=self.generated,
                    ranking=ranking,baseline=baseline,margin=round(margin,5),choice=None,
                    reason="Experimental ranking only. No validated confidence threshold.")


def plan(store,limit):
    if type(limit) is not int or limit not in (3,6,26):
        raise ValueError("Choose three, six or all remaining letters.")
    with store.db() as db:
        bank=store.bank(db,"letter")
        report=summary(db,bank)
    if not report["ready"]:
        raise ValueError("Collect one usable example per letter first.")
    letters=list(report["pending"])
    secrets.SystemRandom().shuffle(letters)
    return bank,[(c,c) for c in letters[:limit]]


def summary(db,bank):
    real=len(set(k for k,s in bank))
    if real<26:
        return dict(ready=False,letters=real)
    bank_id=identity(bank)
    tests=db.execute("""SELECT t.label,t.verdict FROM trials t JOIN pilot_batches p ON p.batch=t.batch
                        WHERE p.bank_id=? AND t.task='letter' AND t.mode='test' ORDER BY t.id""",(bank_id,))
    results=[(c,json.loads(v) if v else None) for c,v in tests]
    usable=[(c,v) for c,v in results if v]
    counts=Counter(c for c,v in usable)
    lowest=min(counts[c] for c in az.LETTERS)
    pending="".join(c for c in az.LETTERS if counts[c]==lowest)
    scores=[(v["ranking"][0]["id"]==c,v["baseline"]==c) for c,v in usable]
    return dict(ready=True,letters=real,parents=len(bank),attempts=len(results),valid=len(usable),
                rounds=lowest,pending=pending,top=sum(a for a,b in scores),
                top3=sum(c in [z["id"] for z in v["ranking"][:3]] for c,v in usable),
                baseline=sum(b for a,b in scores),wins=sum(a and not b for a,b in scores),
                losses=sum(b and not a for a,b in scores),per_source=COPIES,
                generated=usable[-1][1]["generated"] if usable else None)


def stress_check(bank,n=4):
    """A same-source simulation only. Never report this as human accuracy."""
    model=Model(bank)
    rows=[]
    for letter,source in bank:
        for query in views(source,n,stress=True):
            result=model.predict(query)
            rows.append((letter,result))
    return dict(real=model.parents,generated=model.generated,
                synthetic_queries=len(rows),same_parent=True,
                augmented_hits=sum(c==v["ranking"][0]["id"] for c,v in rows),
                baseline_hits=sum(c==v["baseline"] for c,v in rows),
                top3=sum(c in [q["id"] for q in v["ranking"][:3]] for c,v in rows))
