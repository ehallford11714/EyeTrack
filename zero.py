"""Zero paired eye/text training. Purely heuristic motion cues + unrelated English prior."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from scipy.sparse import csr_matrix
from infill import Context
import motion
import morphology

PRIOR=Path(__file__).with_name("english.json")


def prepare(file):
    raw=Path(file).read_bytes()
    if hashlib.sha256(raw).hexdigest()!="0f9ea0b148d553177962a25edd2f56d36342c22576a3253a127b4fbeffa5687d":
        raise ValueError("Expected the pinned English reference file.")
    book=raw.decode("utf8",errors="replace").split("CHAPTER I.",1)[1].split("*** END OF THIS PROJECT")[0]
    docs=[re.findall("[a-z]+",t.lower()) for t in re.split(r"[.?!]+",book)]
    counts=Counter(w for doc in docs for w in doc if len(w)>1 or w in ("a","i"))
    vocab=[w for w,n in counts.most_common(400) if w not in ("alice","hatter","hush","gryphon","dodo","mock")]
    ids=set(vocab)
    context=Context(vocab,[[w for w in doc if w in ids] for doc in docs])
    obj=dict(vocab=vocab,prior=context.prior.tolist(),links=[
        [m.data.round(7).tolist(),m.indices.tolist(),m.indptr.tolist()] for m in context.links])
    PRIOR.write_text(json.dumps(obj,separators=(",",":")),encoding="utf8")


@lru_cache(maxsize=1)
def language():
    obj=json.loads(PRIOR.read_text(encoding="utf8"))
    ctx=Context.__new__(Context)
    ctx.vocab=obj["vocab"]
    ctx.prior=np.array(obj["prior"])
    n=len(ctx.vocab)
    ctx.links=[csr_matrix(tuple(a),shape=(n,n)) for a in obj["links"]]
    return ctx


def estimate(a):
    """Compress mostly forward motion into soft length cues. No letter locations."""
    f=motion.features(a)
    forward=f[:,0]>.5
    if not forward.any():
        return np.array([4.5])
    # Retain time spent retracing as a small modulation of the next movement.
    back=motion.backwards(a)
    retracing=np.r_[False,back[:-1]]
    length=4.5+2*f[:,2]+.45*f[:,3]+.35*f[:,4]+.6*f[:,5]+.5*retracing
    return np.clip(length[forward],1.,10.)[:500]


def predict(a,details=True):
    ctx=language()
    size=np.array([len(w) for w in ctx.vocab])
    def decode(x,show=False):
        # Hypothetical relationship, never trained on a gaze/text pair.
        likelihood=-np.square(x[:,None]-size)/(2*1.65**2)
        p,w=ctx.fill(ctx.prior+likelihood/20)
        original,_=ctx.render(p,w,details=False)
        words,slots=ctx.render(morphology.revise(p,ctx.vocab),w,details=show)
        return " ".join(words),slots," ".join(original)
    lengths=estimate(a)
    text,slots,original=decode(lengths,details)
    base,_,_=decode(np.full(len(lengths),4.5))
    shuffled,_,_=decode(np.random.default_rng(1).permutation(lengths))
    return dict(model="zero-shot-1",text=text,slots=slots,count=len(lengths),baseline=base,
                shuffled=shuffled,training=0,vocabulary=len(ctx.vocab),used=[],before_grammar=original,
                supported=False,reason="No validated mapping from saccades to words. This is a speculative language completion.")


def archived(signal):
    # Existing passage recordings retain jump summaries. No landing coordinates
    # or glyph matches are read. The old extractor used calibrated eye positions.
    events=signal["events"]
    return np.array([[r["angle"],r["jump"],r["velocity"],r["gap"],events[i-1]["duration"]]
                     for i,r in enumerate(events) if i and r.get("jump") and r.get("velocity")])


if __name__=="__main__":
    prepare(sys.argv[1])
