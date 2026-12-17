"""One-reader, 10 × 10 webcam experiment. SQLite is authoritative between blocks."""
import json
import random
import secrets
import textwrap
import numpy as np
import blind_engine
import motion
from memory import encode,now

TASK="blind100"
PROTOCOL="blind-webcam-1"
TEXTS=(
    "The child went into the garden and saw a small white rabbit sitting still under the table near the door.",
    "The queen came into the garden and saw a large white pigeon sitting still under the table near the door.",
    "I found a key in the hall and put it in a box before I went down to the sea.",
    "I found a fan in the room and put it in a box before I came back to the sea.",
    "When the cook opened the door she saw two white birds on the table and a cat near the glass.",
    "When the baby opened the book she saw two small birds in the court and a pig near the house.",
    "We had tea in the house before the game began and then we went out to look for the mouse.",
    "We had tea in the court before the talk began and then we came out to look for the child.",
    "The king asked the jury a question about the key but no one could remember who had seen it last.",
    "The cook asked the king a question about the fan but no one could remember who had seen it last.",
)
# Fixed-pitch type preserves identical line breaks within each pair.
LAYOUTS=[dict(font=font,columns=c,size=s,leading=h) for font in ("Consolas","Courier New")
         for c,s,h in ((22,40,65),(27,38,58),(32,36,55),(38,34,51),(44,32,48))]


def schedule(rng=None):
    """Every block uses every passage and every format once, with fresh order."""
    rng=rng or secrets.SystemRandom()
    texts,formats,shift=[rng.sample(range(10),10) for _ in range(3)]
    plan=[]
    for b in shift:
        batch=[dict(target=k,layout=formats[(i+b)%10]) for i,k in enumerate(texts)]
        rng.shuffle(batch)
        if plan and batch[0]["target"]==plan[-1]["target"]:
            batch[0],batch[1]=batch[1],batch[0]
        plan.extend(batch)
    return plan


def stimulus(slot):
    fmt=LAYOUTS[slot["layout"]]
    return dict(fmt,lines=textwrap.wrap(TEXTS[slot["target"]],width=fmt["columns"]))


def fold(plan,i):
    # Drop the query block and format. Only the intersection has nine remaining
    # examples, so cap every class at eight to hide that imbalance.
    by_class=[[] for _ in TEXTS]
    for j,p in enumerate(plan):
        if j//10==i//10 or p["layout"]==plan[i]["layout"]:
            continue
        by_class[p["target"]].append(j)
    if min(map(len,by_class))!=8:
        raise ValueError("Invalid study schedule.")
    # Sampling is reproducible and independent of any signal or prediction.
    rng=random.Random(51000+i)
    return sorted(j for group in by_class for j in rng.sample(group,8))


def rank(d):
    # Randomization is unnecessary for exact ties. Prefer lower fixed passage ID.
    return sorted(range(len(d)),key=lambda k:(d[k],k))


def comparisons(plan,signals):
    streams=[motion.stream_from(s["events"]) for s in signals]
    vectors=[blind_engine.representation(a) for a in streams]
    results=[]
    for i,a in enumerate(streams):
        bank=[(plan[j]["target"],vectors[j]) for j in fold(plan,i)]
        scores=blind_engine.scores(a,bank)
        result={k:rank(v)[0] for k,v in scores.items()}
        truth=plan[i]["target"]
        result["pair"]=min(sorted((truth,truth^1)),key=lambda j:scores["ordered"][j])
        result["distances"]=[round(v,7) for v in scores["ordered"]]
        results.append(result)
    return results


def grade(record,target):
    truth=motion.normalize(TEXTS[target])
    out=dict(words=len(truth.split()),chars=len(truth))
    for field in ("text","baseline","shuffled"):
        words=record[field]
        out[field]=dict(edits=motion.edits(truth.split(),words.split()),
                        char_edits=motion.edits(truth,words),exact=words==truth)
    out["other_edits"]=motion.edits(motion.normalize(TEXTS[target^1]).split(),record["text"].split())
    return out


def totals(rows):
    if not rows:
        return None
    answer={}
    for method in ("text","baseline","shuffled"):
        def total(name):
            return sum(r["grade"][method][name] for r in rows)
        answer[method]=dict(exact=total("exact"),
                    wer=total("edits")/sum(r["grade"]["words"] for r in rows),
                    cer=total("char_edits")/sum(r["grade"]["chars"] for r in rows))
    answer["n"]=len(rows)
    delta=[r["grade"]["other_edits"]-r["grade"]["text"]["edits"] for r in rows]
    answer["contrast"]=dict(closer=sum(v>0 for v in delta),tie=delta.count(0),
                            farther=sum(v<0 for v in delta))
    if all("match" in r for r in rows):
        answer["identification"]={k:sum(r["match"][k]==r["target"] for r in rows)
                                  for k in ("ordered","shuffled","pair","count")}
    return answer


def _run(db,uid=None):
    if uid is None:
        return db.execute("SELECT * FROM blind_runs ORDER BY rowid DESC LIMIT 1").fetchone()
    obj=db.execute("SELECT * FROM blind_runs WHERE id=?",(uid,)).fetchone()
    if obj is None:
        raise ValueError("Study not found.")
    return obj


def _n(db,uid):
    return db.execute("SELECT count(*) FROM trials WHERE batch=? AND task=? AND error IS NULL",
                      (uid,TASK)).fetchone()[0]


def prepare(store,uid=None,new=False):
    with store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        current=_run(db)
        if current and uid!=current["id"]:
            raise ValueError("Refresh the study before starting a recording.")
        if new and current and _n(db,uid)!=100:
            raise ValueError("Finish the active study before beginning another.")
        if current is None or new:
            uid=secrets.token_hex(8)
            db.execute("INSERT INTO blind_runs VALUES(?,?,?,?)",(uid,now(),PROTOCOL,encode(schedule())))
        elif _n(db,uid)>=100:
            raise ValueError("This study is complete.")
        elif current["protocol"]!=PROTOCOL:
            raise ValueError("Study protocol changed. Use the original release to finish this run.")
        return uid


def next_block(store,uid):
    with store.db() as db:
        plan=json.loads(_run(db,uid)["plan"])
        n=_n(db,uid)
    return [(i,stimulus(plan[i])) for i in range(n,min(100,10*(n//10+1)))]


def _finish(db,uid,plan):
    rows=db.execute("""SELECT id,signal,verdict FROM trials WHERE task=? AND batch=?
                        AND error IS NULL ORDER BY id""",(TASK,uid)).fetchall()
    signals=[json.loads(r["signal"]) for r in rows]
    matches=comparisons(plan,signals)
    for r,match in zip(rows,matches):
        v=json.loads(r["verdict"])
        v["match"]=match
        db.execute("UPDATE trials SET verdict=? WHERE id=?",(encode(v),r["id"]))


def submit(store,uid,index,samples,session):
    """Commit one attempt. Rejections leave the scheduled slot pending."""
    error=None
    signal=record=None
    try:
        signal=motion.measurements(samples)
    except ValueError as exc:
        error=str(exc)
    if signal:
        # The decoder cannot inspect the schedule, stimulus or file metadata.
        record=blind_engine.freeze(motion.stream_from(signal["events"]))
    with store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        plan=json.loads(_run(db,uid)["plan"])
        if _n(db,uid)!=index or index>=100:
            raise ValueError("This study has moved on. Reopen the current block.")
        slot=plan[index]
        if signal and db.execute("SELECT 1 FROM trials WHERE task=? AND fingerprint=?",
                                 (TASK,signal["key"])).fetchone():
            error="Repeated camera signal. Make a fresh recording."
            signal=record=None
        if record:
            record["grade"]=grade(record,slot["target"])
        payload=dict(signal or {},study=dict(index=index,layout=slot["layout"],target=slot["target"],
                             session=session,protocol=PROTOCOL))
        db.execute("""INSERT INTO trials(happened,batch,task,mode,label,signal,fingerprint,verdict,error)
                      VALUES(?,?,?,'test',?,?,?,?,?)""",
                   (now(),uid,TASK,TEXTS[slot["target"]],encode(payload),signal["key"] if signal else None,
                    encode(record) if record else None,error))
        if record and index==99:
            _finish(db,uid,plan)
    return error

def summary(store,uid=None):
    with store.db() as db:
        current=_run(db)
        if current is None:
            return dict(n=0,uid=None,runs=[],attempts=0,misses=[],results=[],complete=False)
        run=_run(db,uid) if uid else current
        history=[dict(uid=r["id"],created=r["created"],n=_n(db,r["id"]))
                 for r in db.execute("SELECT id,created FROM blind_runs ORDER BY rowid DESC")]
        records=db.execute("SELECT * FROM trials WHERE batch=? AND task=? ORDER BY id",
                           (run["id"],TASK)).fetchall()
    complete=sum(r["error"] is None for r in records)==100
    results=[]
    misses=[]
    for row in records:
        s=json.loads(row["signal"])
        meta=s["study"]
        number=meta["index"]+1
        if row["error"]:
            misses.append(dict(number=number,reason=row["error"]))
            continue
        pred=json.loads(row["verdict"])
        if blind_engine.digest(pred,motion.stream_from(s["events"]))!=pred["digest"]:
            raise ValueError("Stored study prediction failed verification.")
        public=dict(number=number,block=(number-1)//10+1,events=len(s["events"]),fps=s["fps"],
                    coverage=s["coverage"],digest=pred["digest"],model=pred["model"])
        if complete:
            public.update(target=meta["target"],reference=row["label"],layout=meta["layout"],
                          session=meta["session"],**pred)
        results.append(public)
    # During collection only tracking quality, aggregate progress and errors are public.
    result=dict(uid=run["id"],created=run["created"],runs=history,protocol=run["protocol"],
                n=len(results),attempts=len(records),results=results,complete=complete,misses=misses)
    if complete:
        result.update(overall=totals(results),first=totals(results[:10]),layouts=LAYOUTS,
                      by_layout=[totals([r for r in results if r["layout"]==k]) for k in range(10)],
                      by_passage=[totals([r for r in results if r["target"]==k]) for k in range(10)])
    return result


def erase(store,uid):
    with store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        if not uid:
            raise ValueError("Select a study first.")
        _run(db,uid)
        db.execute("DELETE FROM trials WHERE batch=? AND task=?",(uid,TASK))
        db.execute("DELETE FROM blind_runs WHERE id=?",(uid,))
