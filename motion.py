"""Direct experimental text estimates from relative eye motion alone.

No screen coordinates, words on a page, layout, landed letters or test transcript
enter predict(). The training pairs contain only motion streams and whole texts.
"""
from collections import Counter
import csv
import hashlib
import io
import math
import re
import numpy as np

VERSION="motion-text-1"
MIN_TEXTS=3
MIN_EVENTS=4


def normalize(text):
    if not isinstance(text,str):
        raise ValueError("Provide an English transcript.")
    words=re.findall(r"[a-z]+",text.lower())
    if not 2<=len(words)<=500 or len(text)>4500:
        raise ValueError("Use an English passage with 2 to 500 words.")
    return " ".join(words)


def measurements(samples):
    """Detect short iris movements using pre/post medians, never screen mapping.

    u, v are the iris offsets along each eye's local axes in eye-width units.
    Detection neither groups fixations nor constructs a sequence of landings.
    """
    a=np.asarray(samples,float)
    if a.ndim!=2 or a.shape[1]!=3 or not 30<=len(a)<=30000:
        raise ValueError("Use at least 30 timestamped iris samples.")
    t=a[:,0]-a[0,0]
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not 1800<=t[-1]<=120000:
        raise ValueError("Use increasing timestamps spanning 1.8 to 120 seconds.")
    xy=a[:,1:]
    good=np.isfinite(xy).all(axis=1)&(abs(xy)<=.5).all(axis=1)
    fps=1000*(len(t)-1)/t[-1]
    if good.mean()<.72 or fps<15 or np.diff(np.r_[0.,t[good],t[-1]]).max()>500:
        raise ValueError("Insufficient tracking. Try steadier lighting, a stable head and at least 15 fps.")
    # Reject brief glitches and never differentiate across missing samples.
    width=max(2,min(8,round(fps*.075)))
    frame=1000/fps
    delta=np.diff(xy,axis=0)
    intact=good[:-1]&good[1:]&(np.diff(t)<max(85,2*frame))
    noise=np.median(np.linalg.norm(delta[intact],axis=1))
    threshold=max(.012,float(noise)*2.6)
    candidates=[]
    for i in range(width,len(t)-width+1):
        if not intact[i-width:i+width-1].all():
            continue
        before,after=xy[i-width:i],xy[i:i+width]
        start,end=np.median(before,axis=0),np.median(after,axis=0)
        dx,dy=end-start
        amplitude=math.hypot(dx,dy)
        if amplitude<threshold or amplitude>.38:
            continue
        jitter=np.median(np.r_[np.linalg.norm(before-start,axis=1),np.linalg.norm(after-end,axis=1)])
        if jitter>.36*amplitude:
            continue
        candidates.append((amplitude-1.7*jitter,i,dx,dy))
    chosen=[]
    for _,i,dx,dy in sorted(candidates,reverse=True):
        if any(abs(t[i]-t[j])<115 for j,_,_ in chosen):
            continue
        chosen.append((i,dx,dy))
    events=[]
    for i,dx,dy in sorted(chosen):
        amplitude=math.hypot(dx,dy)
        direction=np.array([dx,dy])/amplitude
        j=i-1
        left=max(0,i-width)
        right=min(len(t)-1,i+width-1)
        while j>left and delta[j-1]@direction>amplitude*.13:
            j-=1
        k=i
        while k<right and delta[k]@direction>amplitude*.13:
            k+=1
        span=max(1.,t[k]-t[j])
        events.append(dict(start=round(float(t[j]),2),span=round(float(span),2),
                     angle=round(math.degrees(math.atan2(-dy,-dx)),2),amplitude=round(amplitude,6),
                     speed=round(amplitude*1000/span,5)))
    if len(events)<MIN_EVENTS:
        raise ValueError("Fewer than four clear eye movements. Try a longer passage with larger print.")
    stream=stream_from(events)
    return dict(events=events,version=VERSION,unit="eye_width",fps=round(float(fps),1),
                coverage=round(float(good.mean()),3),duration=round(float(t[-1])),
                key=hashlib.sha256(stream.astype("<f8").tobytes()).hexdigest())


def from_csv(source):
    reader=csv.DictReader(io.StringIO(source.lstrip("\ufeff")))
    if not {"ms","u","v"}.issubset(reader.fieldnames or []):
        raise ValueError("Choose face tracker samples with ms, u, v (relative iris offsets).")
    rows=[]
    for row in reader:
        if row.get("phase","read")!="read":
            continue
        try:
            valid=row.get("status","ok")=="ok" and row.get("u") and row.get("v")
            rows.append([float(row["ms"]),float(row["u"]) if valid else None,
                         float(row["v"]) if valid else None])
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError("Invalid iris samples.") from exc
    return measurements(rows)


def stream_from(events):
    """Only five motor quantities. No absolute timing or spatial location."""
    result=[]
    for i,e in enumerate(events):
        gap=max(0,e["start"]-events[i-1]["start"]-events[i-1]["span"]) if i else 0.
        result.append([e["angle"],e["amplitude"],e["speed"],e["span"],gap])
    return np.asarray(result,dtype=float)


def backwards(a):
    """Predominantly leftward in reader space. Includes possible line returns."""
    return np.cos(np.radians(a[:,0])) < -math.sqrt(.5)


def reversals(a):
    left=backwards(a)
    right=np.cos(np.radians(a[:,0]))>math.sqrt(.5)
    return right[:-2]&left[1:-1]&right[2:]


def features(events):
    a=np.asarray(events,float)
    if a.ndim!=2 or a.shape[1]!=5 or not MIN_EVENTS<=len(a)<=1500:
        raise ValueError("Expected movement records with five measurements.")
    if not np.isfinite(a).all() or (a[:,1:4]<=0).any() or (a[:,4]<0).any():
        raise ValueError("Invalid movement measurements.")
    angle=np.radians(a[:,0])
    logs=np.log(np.maximum(a[:,1:],.001))
    logs[:,3]=np.log1p(a[:,4]/50.)
    logs[:,:2]-=np.median(logs[:,:2],axis=0)
    logs[:,2]-=np.log(40.)
    logs[:,3]-=np.log(5.)
    return np.c_[np.cos(angle),np.sin(angle),np.clip(logs,-3,3)]


def windows(f,count):
    # Weak uniform alignment during training. Prediction length is estimated
    # independently from movement count, without a test word or letter count.
    center=(np.arange(count)+.5)*len(f)/count-.5
    q=np.clip(center[:,None]+np.array([-1,0,1]),0,len(f)-1)
    left=q.astype(int)
    w=(q-left)[:,:,None]
    return (f[left]*(1-w)+f[np.minimum(left+1,len(f)-1)]*w).reshape(count,-1)


class Head:
    """Regularized random-feature regression, trained per reader and target unit."""
    def __init__(self,training,words):
        samples=[]
        labels=[]
        ratios=[]
        for f,text in training:
            tokens=text.split() if words else list(text)
            samples.append(windows(f,len(tokens)))
            labels.extend(tokens)
            ratios.append(len(tokens)/len(f))
        self.ratio=float(np.median(ratios))
        self.limit=500 if words else 4500
        counts=Counter(labels)
        self.vocab=list(counts)
        self.common=counts.most_common(1)[0][0]
        indices={word:i for i,word in enumerate(self.vocab)}
        x=np.vstack(samples)
        self.mean=x.mean(axis=0)
        self.sd=np.maximum(x.std(axis=0),.25)
        self.projection=np.random.default_rng(1).normal(0,.32,(x.shape[1],48))
        z=self.project(x)
        # Accumulate one-hot targets without allocating a dense labels matrix.
        rhs=np.zeros((len(indices),z.shape[1]))
        np.add.at(rhs,[indices[w] for w in labels],z)
        self.weights=np.linalg.solve(z.T@z+2*np.eye(z.shape[1]),rhs.T)

    def project(self,x):
        x=np.clip((x-self.mean)/self.sd,-4,4)
        return np.column_stack([np.ones(len(x)),x,np.tanh(x@self.projection)])

    def evidence(self,f):
        n=min(self.limit,max(1,round(len(f)*self.ratio)))
        return self.project(windows(f,n))@self.weights

    def predict(self,f):
        scores=self.evidence(f)
        return [self.vocab[i] for i in np.argmax(scores,axis=1)]


class Decoder:
    def __init__(self,pairs):
        training=[(features(a),normalize(text)) for a,text in pairs]
        self.seen={t for _,t in training}
        if len(self.seen)<MIN_TEXTS:
            raise ValueError("First label three separate training passages in Unknown text.")
        self.words=Head(training,True)
        self.chars=Head(training,False)
        self.context={}
        self.documents=[t for _,t in training]

    def independent(self,movements):
        f=features(movements)
        words=self.words.predict(f)
        spelling=" ".join("".join(self.chars.predict(f)).split())
        # Same length, same movement values, different order.
        shuffled=np.random.default_rng(1).permutation(f)
        control=self.words.predict(shuffled)
        return dict(model=VERSION,text=" ".join(words),spelling=spelling,
                    shuffled=" ".join(control),baseline=" ".join([self.words.common]*len(words)),
                    count=len(words),training=len(self.seen),vocabulary=len(self.words.vocab))

    def _model(self,words=True):
        from infill import Context
        if words not in self.context:
            head=self.words if words else self.chars
            self.context[words]=Context(head.vocab,[s.split() if words else list(s) for s in self.documents])
        return self.context[words]

    def predict(self,movements,details=True):
        f=features(movements)
        head=self.words
        ctx=self._model()
        evidence=head.evidence(f)
        prob,weights=ctx.fill(evidence)
        original,_=ctx.render(prob,weights,details=False)
        if details:
            import morphology
            prob=morphology.revise(prob,ctx.vocab)
        words,slots=ctx.render(prob,weights,details=details)
        shuffled=head.evidence(np.random.default_rng(1).permutation(f))
        def compare(scores):
            prob,weights=ctx.fill(scores)
            if details:
                prob=morphology.revise(prob,ctx.vocab)
            return ctx.render(prob,weights,details=False)[0]
        control=compare(shuffled)
        # Match inferred length to isolate language dependencies from motion evidence.
        prior=compare(np.broadcast_to(ctx.prior,evidence.shape))
        result=dict(model="dependency-attention-1",text=" ".join(words),slots=slots,
                    independent=" ".join(head.predict(f)),shuffled=" ".join(control),
                    baseline=" ".join(prior),count=len(words),training=len(self.seen),
                    vocabulary=len(head.vocab))
        if details:
            result.update(before_grammar=" ".join(original),model="dependency-morph-1")
            ctx=self._model(False)
            letters,chars=ctx.render(*ctx.fill(self.chars.evidence(f)))
            result.update(spelling="".join(letters),characters=chars)
        return result


def edits(reference,guess):
    """Levenshtein distance via a bit-vector dynamic program."""
    n=len(reference)
    if not n:
        return len(guess)
    masks={}
    for i,k in enumerate(reference):
        masks[k]=masks.get(k,0)|(1<<i)
    score=n
    last=1<<(n-1)
    vp,vn=~0,0
    for token in guess:
        x=masks.get(token,0)|vn
        d=(((x&vp)+vp)^vp)|x
        hp=vn|~(d|vp)
        hn=vp&d
        score+=int(bool(hp&last))-int(bool(hn&last))
        hp=(hp<<1)|1
        vp=(hn<<1)|~(d|hp)
        vn=hp&d
    return score


def score(result,text):
    truth=normalize(text)
    words=truth.split()
    return dict(words=len(words),letters=len(truth),errors=edits(words,result["text"].split()),
                shuffled=edits(words,result["shuffled"].split()),
                baseline=edits(words,result["baseline"].split()),
                independent=edits(words,result.get("independent",result["text"]).split()),
                spelling=edits(truth,result["spelling"]) if "spelling" in result else None,
                exact=truth==result["text"])
