"""Open-text rerun with soft dependencies and matched-length controls."""
from benchmark_motion import load, movement_stream, motion, Counter, Path, sys, np, json


def run(path):
    streams,text=load(path)
    totals=Counter()
    differences=[]
    for i,raw in enumerate(streams.values()):
        events={k:movement_stream(rows) for k,rows in raw.items()}
        valid={k:a for k,a in events.items() if len(a)>=motion.MIN_EVENTS}
        reader=Counter()
        for book in sorted({k[0] for k in valid}):
            decoder=motion.Decoder([(a,text[k]) for k,a in valid.items() if k[0]!=book])
            for k,a in valid.items():
                if k[0]!=book:
                    continue
                answer=decoder.predict(a,details=False)
                if text[k] in decoder.seen:
                    raise ValueError("Overlap")
                m=motion.score(answer,text[k])
                for key in ("errors","shuffled","baseline","independent","exact","words"):
                    reader[key]+=m[key]
                reader["trials"]+=1
        totals.update(reader)
        differences.append((reader["errors"]-reader["independent"])/reader["words"])
        if (i+1)%10==0:
            print(i+1,"readers tested",file=sys.stderr,flush=True)
    res=dict(totals)
    res.update(readers=len(streams),mean_reader_delta=float(np.mean(differences)),
               paired_bootstrap_95=np.quantile(np.random.default_rng(1).choice(
                   differences,(5000,len(differences))).mean(1),[.025,.975]).tolist())
    return res


if __name__=="__main__":
    result=run(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2),encoding="utf8")
