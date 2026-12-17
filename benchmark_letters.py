"""Estimate word-initial associations, not isolated glyph responses, on SB-SAT."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import re
import string
import sys
import numpy as np
from benchmark_motion import SHA256
import hashlib

AZ=string.ascii_uppercase


def rows(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Expected the pinned SB-SAT report.")
    trials=defaultdict(list)
    with path.open(encoding="utf8",errors="replace",newline="") as f:
        for r in csv.DictReader(f):
            if r["type"]=="reading":
                trials[r["RECORDING_SESSION_LABEL"],r["book_name"],r["page"]].append(
                    (r["PREVIOUS_SAC_ANGLE"],r["PREVIOUS_SAC_AMPLITUDE"],r["PREVIOUS_SAC_AVG_VELOCITY"],
                     r["PREVIOUS_SAC_CONTAINS_BLINK"],r["CURRENT_FIX_DURATION"],
                     r["CURRENT_FIX_INTEREST_AREA_ID"],r["CURRENT_FIX_INTEREST_AREA_LABEL"]))
    for (reader,book,_),seq in trials.items():
        seen=set()
        for i,r in enumerate(seq):
            key=r[5]
            if not key.isdigit() or key in seen:
                continue
            seen.add(key)
            if i==0 or i+1==len(seq) or r[3]!="false" or seq[i+1][3]!="false":
                continue
            word="".join(re.findall("[A-Z]",r[6].upper()))
            if not word:
                continue
            try:
                a,x,v=map(float,r[:3])
                b,y,w=map(float,seq[i+1][:3])
                before=float(seq[i-1][4])
                after=float(r[4])
            except ValueError:
                continue
            if not all(math.isfinite(z) for z in (x,v,y,w,before,after,a,b)) or min(x,v,y,w,before,after)<=0:
                continue
            yield reader,book,word,[a,x,v,1000*x/v,before,after,b,y,w,1000*y/w]


def run(path):
    readers,books,words,events=zip(*rows(path))
    _,readers=np.unique(readers,return_inverse=True)
    _,books=np.unique(books,return_inverse=True)
    d=np.array(events)
    a,b=np.radians(d[:,0]),np.radians(d[:,6])
    left=np.cos(b)<-math.sqrt(.5)
    initial=np.array([AZ.index(w[0]) for w in words])
    present=np.array([[int(c in w) for c in AZ] for w in words],dtype=float)
    # No word length, identity, position, pupil, participant or page ID as features.
    f=np.c_[np.cos(a),np.sin(a),np.cos(b),np.sin(b),left,
            np.log(d[:,[1,2,3,4,5,7,8,9]])]
    y=np.eye(26)[initial]
    choice=np.empty(len(d),int)
    common=np.empty(len(d),int)
    presence=np.zeros_like(present)
    for book in range(len(set(books))):
        for fold in range(5):
            train=(books!=book)&(readers%5!=fold)
            test=(books==book)&(readers%5==fold)
            mean,sd=f[train].mean(0),np.maximum(f[train].std(0),1e-6)
            x=np.clip((f-mean)/sd,-4,4)
            x=np.c_[np.ones(len(x)),x,x*x]
            # Class-balanced, regularized least squares. Identical folds for
            # separate multi-label presence estimates.
            counts=y[train].sum(0)
            common[test]=int(np.argmax(counts))
            weights=train.sum()/(np.count_nonzero(counts)*np.maximum(counts[initial[train]],1))
            xt=x[train].T*weights
            reg=50*np.eye(x.shape[1])
            model=np.linalg.solve(xt@x[train]+reg,xt@y[train])
            logits=x[test]@model
            logits[:,counts==0]=-np.inf
            choice[test]=np.argmax(logits,axis=1)
            xt=x[train].T
            m=np.linalg.solve(xt@x[train]+reg,xt@present[train])
            presence[test]=x[test]@m>=present[train].mean(0)
    unique=np.asarray(words)
    def profile(mask):
        n=int(mask.sum())
        if not n:
            return None
        z=d[mask]
        forward=z[np.abs(z[:,0])<=45,0]
        def quartiles(values):
            return [round(float(v),2) for v in np.percentile(values,[25,50,75])]
        return dict(n=n,types=len(set(unique[mask])),readers=len(set(readers[mask])),
                    passages=len(set(books[mask])),gap=quartiles(z[:,4]),dwell=quartiles(z[:,5]),
                    angle=quartiles(forward) if len(forward) else None,amplitude=quartiles(z[:,1]),
                    speed=quartiles(z[:,2]),span=quartiles(z[:,3]),left_pct=round(100*left[mask].mean(),2))
    table={}
    for i,c in enumerate(AZ):
        first=initial==i
        anypos=present[:,i]==1
        balanced=(presence[anypos,i].mean()+1-presence[~anypos,i].mean())/2 if anypos.any() else None
        table[c]=dict(initial=profile(first),contains=profile(anypos),
                      recall=float((choice[first]==i).mean()) if first.any() else None,
                      presence_accuracy=float(balanced) if balanced is not None else None)
    return dict(letters=table,samples=len(d),readers=len(set(readers)),classes=len(set(initial)),
                balanced=float(np.mean([v["recall"] for v in table.values() if v["initial"]])),
                accuracy=float((choice==initial).mean()),majority=float((common==initial).mean()),
                mean_presence=float(np.mean([v["presence_accuracy"] for v in table.values() if v["contains"]])))


if __name__=="__main__":
    p=Path(sys.argv[1])
    result=run(p)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2),encoding="utf8")
    print({k:v for k,v in result.items() if k!="letters"})
    for c,r in result["letters"].items():
        print(c,(r["initial"] or {}).get("n"),(r["contains"] or {}).get("types"),r["presence_accuracy"])
