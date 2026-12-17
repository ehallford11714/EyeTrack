"""Reader-dependent, passage-disjoint evaluation on SB-SAT. Emits aggregates only.

python benchmark_motion.py path/to/18sat_fixfinal.csv
"""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"

from collections import defaultdict, Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import motion

SHA256="44c23228e64de64d888cd99dc3809df4f01264ce0f6518db3f3b5cd430efc78d"


def load(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Expected the pinned SB-SAT fixation report. See METHODS.md.")
    pages=defaultdict(dict)
    streams=defaultdict(lambda:defaultdict(list))
    with path.open(encoding="utf8",errors="replace",newline="") as f:
        for r in csv.DictReader(f):
            if r["type"]!="reading":
                continue
            page=(r["book_name"],r["page"])
            # The page answer key comes from the unique printed word IDs.
            # No subject's visited-word sequence is used as the transcript.
            key=r["CURRENT_FIX_INTEREST_AREA_ID"]
            if key.isdigit():
                word=r["CURRENT_FIX_INTEREST_AREA_LABEL"]
                if pages[page].setdefault(int(key),word)!=word:
                    raise ValueError("Conflicting page labels")
            rows=streams[r["RECORDING_SESSION_LABEL"]][page]
            # Only motor columns enter the model. The next row's preceding
            # saccade is preceded by this row's fixation duration.
            rows.append([r["PREVIOUS_SAC_ANGLE"],r["PREVIOUS_SAC_AMPLITUDE"],
                        r["PREVIOUS_SAC_AVG_VELOCITY"],r["PREVIOUS_SAC_CONTAINS_BLINK"],
                        r["CURRENT_FIX_DURATION"]])
    answers={}
    for page,labels in pages.items():
        if sorted(labels)!=list(range(1,len(labels)+1)):
            raise ValueError("Incomplete printed page")
        answers[page]=motion.normalize(" ".join(labels[i] for i in sorted(labels)))
    return streams,answers


def movement_stream(rows):
    events=[]
    for i,(angle,amplitude,speed,blink,_) in enumerate(rows):
        if not i or blink!="false":
            continue
        try:
            a,x,v,gap=map(float,[angle,amplitude,speed,rows[i-1][4]])
        except ValueError:
            continue
        if x>0 and v>0 and gap>=0 and all(math.isfinite(y) for y in (a,x,v,gap)):
            events.append([a,x,v,1000*x/v,gap])
    return np.array(events)


def identify(data):
    """Separate positive control. Four known passages, held-out readers.

    Use the first 250 valid movements, discarding total length and page count.
    Both conditions receive exactly 250 events from the same eligible readings.
    """
    def signature(a):
        f=motion.features(a)
        moment=np.r_[f.mean(0),f.std(0),np.percentile(f,[10,50,90],axis=0).ravel()]
        ratios=[motion.backwards(a).mean(),motion.reversals(a).mean()]
        return np.r_[moment,ratios,(f[:-1]*f[1:]).mean(0)]
    books=sorted({b for d in data for b,_ in d})
    x=[]
    for reader in data:
        block=[]
        for b in books:
            rows=[reader[k] for k in sorted(reader) if k[0]==b]
            if not rows:
                break
            a=np.concatenate(rows)
            right=a[~motion.backwards(a)]
            if len(right)<250:
                break
            block.append([signature(a[:250]),signature(right[:250])])
        if len(block)==len(books):
            x.append(block)
    x=np.array(x)
    results=dict(readers=len(x),classes=len(books),trials=len(x)*len(books),events_per_trial=250)
    labels=np.eye(len(books))
    for j,condition in enumerate(("full","without_left")):
        hits=0
        for i in range(len(x)):
            train=np.delete(x[:,:,j,:],i,axis=0).reshape(-1,x.shape[-1])
            mean,std=train.mean(0),np.maximum(train.std(0),1e-6)
            z=(train-mean)/std
            w=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@np.tile(labels,(len(x)-1,1)))
            score=(x[i,:,j,:]-mean)/std@w
            hits+=int((np.argmax(score,axis=1)==np.arange(len(books))).sum())
        results[condition]=hits
    return results


def run(path):
    streams,text=load(path)
    totals=Counter()
    by_book=defaultdict(Counter)
    differences=[]
    comparison=Counter()
    left_differences=[]
    data=[]
    for raw in streams.values():
        records={k:movement_stream(s) for k,s in raw.items()}
        valid={k:a for k,a in records.items() if len(a)>=motion.MIN_EVENTS}
        data.append(valid)
        reduced={k:a[~motion.backwards(a)] for k,a in valid.items()}
        reduced={k:a for k,a in reduced.items() if len(a)>=motion.MIN_EVENTS}
        totals["excluded"]+=len(raw)-len(valid)
        reader=Counter()
        paired=Counter()
        for book in sorted({k[0] for k in valid}):
            training=[(a,text[k]) for k,a in valid.items() if k[0]!=book]
            decoder=motion.Decoder(training)
            training2=[(a,text[k]) for k,a in reduced.items() if k[0]!=book]
            stripped=motion.Decoder(training2)
            for page,m in valid.items():
                if page[0]!=book:
                    continue
                result=decoder.independent(m)
                # The true page is accessed for grading only after generating the guesses.
                if text[page] in decoder.seen:
                    raise ValueError("Training overlap")
                metrics=motion.score(result,text[page])
                if page in reduced:
                    other=motion.score(stripped.independent(reduced[page]),text[page])
                    metrics2=dict(trials=1,words=metrics["words"],full=metrics["errors"],
                                  without_left=other["errors"],reversals=int(motion.reversals(m).sum()),
                                  left=int(motion.backwards(m).sum()),events=len(m))
                    comparison.update(metrics2)
                    paired.update(metrics2)
                metrics["trials"]=1
                metrics["unseen_words"]=sum(w not in decoder.words.vocab for w in text[page].split())
                for bucket in (totals,by_book[book],reader):
                    bucket.update(metrics)
        differences.append((reader["errors"]-reader["shuffled"])/reader["words"])
        left_differences.append((paired["full"]-paired["without_left"])/paired["words"])
    rng=np.random.default_rng(1)
    means=rng.choice(differences,(5000,len(differences))).mean(axis=1)
    comparison["mean_reader_difference"]=float(np.mean(left_differences))
    comparison["bootstrap_95"]=np.quantile(rng.choice(left_differences,(5000,len(left_differences))).mean(1),
                                            [.025,.975]).tolist()
    return dict(version=motion.VERSION,dataset="SB-SAT",sha256=SHA256,readers=len(streams),
                no_left_comparison=dict(comparison),identification=identify(data),
                totals=dict(totals),by_book={k:dict(v) for k,v in by_book.items()},
                mean_reader_wer_difference=float(np.mean(differences)),
                reader_bootstrap_95=np.quantile(means,[.025,.975]).tolist())


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
