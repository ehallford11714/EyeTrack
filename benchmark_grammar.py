"""Evaluate post-hoc grammar and zero-shot modes on the first page of each book."""
from benchmark_motion import load,movement_stream,Counter,Path,sys,np,json,motion
import zero
import morphology


def run(path):
    streams,text=load(path)
    result=Counter()
    for raw in streams.values():
        events={k:movement_stream(rows) for k,rows in raw.items()}
        valid={k:a for k,a in events.items() if len(a)>=motion.MIN_EVENTS}
        for k,a in valid.items():
            if k[1]!="1":
                continue
            blind=zero.predict(a,details=False)
            decoder=motion.Decoder([(e,text[p]) for p,e in valid.items() if p[0]!=k[0]])
            ctx=decoder._model()
            p,w=ctx.fill(decoder.words.evidence(motion.features(a)))
            pure=ctx.render(p,w,False)[0]
            revised=ctx.render(morphology.revise(p,ctx.vocab),w,False)[0]
            gold=text[k].split()
            result.update(dict(trials=1,words=len(gold),zero=motion.edits(gold,blind["text"].split()),
                zero_prior=motion.edits(gold,blind["baseline"].split()),zero_exact=int(blind["text"]==text[k]),
                attention=motion.edits(gold,pure),grammar=motion.edits(gold,revised),
                grammar_exact=int(revised==gold)))
    return dict(result)


if __name__=="__main__":
    result=run(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2),encoding="utf8")
