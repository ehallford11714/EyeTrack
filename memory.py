"""Local SQLite storage and training / evaluation boundary for EyeTrack."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sqlite3
import cognition
import codec
import sequence
import facial
import motion
import time
import alphabet
import augment
import scanpath
from protocol import layout

MODELS={"letter":alphabet, "passage":scanpath}
PRESETS=["THE OWL|FLIES AT|DUSK", "WAVES ROLL IN", "THE RIVER WINDS|THROUGH THE VALLEY"]
RNG=secrets.SystemRandom()


def encode(value):
    return json.dumps(value,allow_nan=False,separators=(",",":"))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Memory:
    def __init__(self, path):
        self.path=Path(path)
        self.path.parent.mkdir(exist_ok=True,parents=True)
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS passages (id TEXT PRIMARY KEY, body TEXT UNIQUE NOT NULL);
            CREATE TABLE IF NOT EXISTS notes (batch TEXT PRIMARY KEY, rating INTEGER, energy INTEGER, probes TEXT);
            CREATE TABLE IF NOT EXISTS blind_runs (
                id TEXT PRIMARY KEY, created TEXT NOT NULL, protocol TEXT NOT NULL, plan TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pilot_batches (batch TEXT PRIMARY KEY,bank_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS trials (
                id INTEGER PRIMARY KEY, happened TEXT NOT NULL, batch TEXT NOT NULL,
                task TEXT NOT NULL, mode TEXT NOT NULL, label TEXT, signal TEXT,
                fingerprint TEXT, verdict TEXT, error TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS no_replay ON trials(task,fingerprint)
                WHERE fingerprint IS NOT NULL;
            """)
            if not db.execute("SELECT count(*) FROM passages").fetchone()[0]:
                db.executemany("INSERT INTO passages VALUES (?,?)",[(secrets.token_hex(5),s) for s in PRESETS])

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path,timeout=8)) as db, db:
            db.row_factory=sqlite3.Row
            yield db

    def add_passage(self, text):
        if not isinstance(text,str) or len(text)>100:
            raise ValueError("Enter one to three short lines.")
        text="|".join(layout(text.strip().replace("\r","").replace("\n","|"))["lines"])
        with self.db() as db:
            if db.execute("SELECT 1 FROM passages WHERE lower(body)=lower(?)",(text,)).fetchone():
                raise ValueError("That passage is already in the library.")
            uid=secrets.token_hex(5)
            db.execute("INSERT INTO passages VALUES (?,?)",(uid,text))
        return uid

    def bank(self, db, task):
        return [(r["label"],json.loads(r["signal"])) for r in db.execute(
            "SELECT label,signal FROM trials WHERE mode='train' AND task=? AND error IS NULL",(task,))]

    def labels(self,db,task):
        if task == "letter":
            return {c:c for c in alphabet.LETTERS}
        if task != "passage":
            raise ValueError("Invalid trial type.")
        return {r[0]:r[1] for r in db.execute("SELECT id,body FROM passages ORDER BY rowid")}

    def schedule(self,task,mode,selected=None):
        with self.db() as db:
            labels=self.labels(db,task)
            counts=Counter(k for k,_ in self.bank(db,task))
        if mode=="train":
            if task=="letter":
                lowest=min(counts[k] for k in labels)
                order=[k for k in labels if counts[k]==lowest]
            else:
                if (not isinstance(selected,list) or not 1<=len(selected)<=5
                        or not all(isinstance(k,str) and k in labels for k in selected)
                        or len(set(selected))!=len(selected)):
                    raise ValueError("Choose one to five different passages.")
                order=selected*2
        elif mode=="test":
            order=[k for k in labels if counts[k]>=2]
            if task=="letter" and len(order)<26:
                raise ValueError("Finish two full A–Z training rounds first.")
            if task=="passage":
                if len(order)<2:
                    raise ValueError("Train on at least two different passages twice each.")
                order=[RNG.choice(order)]
        else:
            raise ValueError("Unknown mode.")
        RNG.shuffle(order)
        return [(k,labels[k]) for k in order]

    def save(self,task,mode,trials,source="camera",rating=None,probes=None,energy=None,pilot=None):
        if task not in MODELS or mode not in ("train","test","infer") or not trials:
            raise ValueError("Invalid recording request.")
        model=MODELS[task]
        batch=secrets.token_hex(8)
        ids=[]
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if any(v is not None and (type(v) is not int or not 1<=v<=5) for v in (rating,energy)):
                raise ValueError("Ratings must be 1 to 5 or skipped.")
            if source=="camera":
                db.execute("INSERT INTO notes VALUES(?,?,?,?)",(batch,rating,energy,encode(probes or [])))
            labels=self.labels(db,task)
            bank=self.bank(db,task) if mode!="train" else []
            if pilot is not None:
                if (task,mode,source)!=("letter","test","camera") or pilot.bank_id!=augment.identity(bank):
                    raise ValueError("The training set changed. Start a fresh augmented test.")
                db.execute("INSERT INTO pilot_batches VALUES(?,?)",(batch,pilot.bank_id))
            for trial in trials:
                label,points,error=trial[:3]
                face=trial[3] if len(trial)>3 else None
                optical=trial[4] if len(trial)>4 else None
                face_enabled=bool(trial[5]) if len(trial)>5 else len(trial)>3
                if (mode=="infer" and label is not None) or (mode!="infer" and label not in labels):
                    raise ValueError("Invalid answer key.")
                signal=verdict=fingerprint=None
                try:
                    if error:
                        raise ValueError(error)
                    signal=model.extract(points)
                    fingerprint=signal["key"]
                    if db.execute("SELECT 1 FROM trials WHERE task=? AND fingerprint=?",
                                  (task,fingerprint)).fetchone():
                        raise ValueError("Duplicate gaze recording. Use a new reading.")
                    if mode!="train":
                        # This is the only classifier call. The answer is stored separately
                        # after scoring. Test and imported predictions never update training.
                        start=time.perf_counter_ns()
                        verdict=(pilot.predict(signal) if pilot is not None
                                 else model.predict(signal,bank,labels) if task=="passage"
                                 else model.predict(signal,bank))
                        verdict["inference_us"]=round((time.perf_counter_ns()-start)/1000)
                        verdict["inference_ms"]=verdict["inference_us"]/1000
                        if face_enabled:
                            verdict["combined"]=facial.combine(verdict,face,bank,task)
                        if optical:
                            import optics
                            comparison=optics.compare(verdict,optical,bank)
                            if comparison:
                                verdict["optical"]=comparison
                    if face is not None:
                        signal["face"]=face
                    signal["face_enabled"]=face_enabled
                    if optical:
                        signal["optics"]=optical
                except ValueError as exc:
                    if source=="file":
                        raise
                    error=str(exc)
                    signal=verdict=fingerprint=None
                row=db.execute("""INSERT INTO trials
                    (happened,batch,task,mode,label,signal,fingerprint,verdict,error)
                    VALUES(?,?,?,?,?,?,?,?,?)""",
                    (now(),batch,task,mode,label,encode(signal) if signal else None,fingerprint,
                     encode(verdict) if verdict else None,error))
                ids.append(row.lastrowid)
        return ids

    def infer_csv(self, task, text):
        if not isinstance(text,str) or len(text)>3_000_000:
            raise ValueError("Use a CSV smaller than 3 MB.")
        return self.save(task,"infer",[(None,scanpath.from_csv(text),None)],"file")[0]

    def motion_save(self,signal,mode):
        if mode not in ("train","infer","zero"):
            raise ValueError("Choose a practice reading or a new prediction.")
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM trials WHERE task='motion' AND fingerprint=?",
                          (signal["key"],)).fetchone():
                raise ValueError("That recording has already been saved. Use a new reading.")
            verdict=None
            if mode=="zero":
                import zero
                start=time.perf_counter_ns()
                verdict=zero.predict(motion.stream_from(signal["events"]))
                verdict["inference_ms"]=round((time.perf_counter_ns()-start)/1e6,3)
            if mode=="infer":
                pairs=[(motion.stream_from(s["events"]),label) for label,s in self.bank(db,"motion")]
                model=motion.Decoder(pairs)
                start=time.perf_counter_ns()
                verdict=model.predict(motion.stream_from(signal["events"]))
                verdict["inference_ms"]=round((time.perf_counter_ns()-start)/1e6,3)
                # A frozen set of one-way fingerprints preserves the grading
                # exclusion even if training examples are forgotten later.
                import hashlib
                verdict["used"]=[hashlib.sha256(t.encode()).hexdigest() for t in sorted(model.seen)]
            row=db.execute("""INSERT INTO trials
               (happened,batch,task,mode,label,signal,fingerprint,verdict,error)
               VALUES(?,?,'motion','infer',NULL,?,?,?,NULL)""",
               (now(),secrets.token_hex(8),encode(signal),signal["key"],encode(verdict) if verdict else None))
            return row.lastrowid

    def motion_label(self,uid,text):
        import hashlib
        truth=motion.normalize(text)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            r=db.execute("SELECT * FROM trials WHERE task='motion' AND id=? AND label IS NULL",
                         (int(uid),)).fetchone()
            if not r:
                raise ValueError("Choose an unlabeled motion reading.")
            v=json.loads(r["verdict"]) if r["verdict"] else None
            if v:
                if hashlib.sha256(truth.encode()).hexdigest() in v["used"]:
                    raise ValueError("This text was used in training. It cannot be graded as unseen.")
                v["score"]=motion.score(v,truth)
            elif db.execute("SELECT 1 FROM trials WHERE task='motion' AND mode='test' AND label=?",
                            (truth,)).fetchone():
                raise ValueError("This passage is reserved for testing.")
            db.execute("UPDATE trials SET mode=?,label=?,verdict=? WHERE id=?",
                       ("test" if v else "train",truth,encode(v) if v else None,int(uid)))

    def motion_state(self,uid=None):
        with self.db() as db:
            rows=db.execute("""SELECT id,happened,mode,label,verdict IS NOT NULL AS predicted
                               FROM trials WHERE task='motion' ORDER BY id DESC""").fetchall()
            history=[dict(id=r["id"],happened=r["happened"],mode=r["mode"],
                          predicted=bool(r["predicted"])) for r in rows]
            labels={r["label"] for r in rows if r["mode"]=="train"}
            item=None
            if rows:
                row=db.execute("SELECT * FROM trials WHERE id=? AND task='motion'",
                               (int(uid) if uid else rows[0]["id"],)).fetchone()
                if row:
                    signal=json.loads(row["signal"])
                    series=motion.stream_from(signal["events"])
                    v=json.loads(row["verdict"]) if row["verdict"] else None
                    if v:
                        v.pop("used",None)
                    item=dict(id=row["id"],mode=row["mode"],happened=row["happened"],
                              label=row["label"],result=v,signal=signal,
                              left=int(motion.backwards(series).sum()),turns=int(motion.reversals(series).sum()))
            return dict(training=len(labels),history=history,item=item,
                        words=len({w for l in labels for w in l.split()}))

    def detail(self,uid):
        with self.db() as db:
            r=db.execute("SELECT * FROM trials WHERE id=?",(int(uid),)).fetchone()
            if not r or r["task"] in ("motion","blind100"):
                raise ValueError("Trial no longer exists.")
            item=dict(r)
            item["signal"]=codec.visualize(json.loads(r["signal"])) if r["signal"] else None
            if item["task"]=="letter" and item["signal"]:
                profile=alphabet.trajectory100(item["signal"])
                item["trajectory100"]=profile.round(4).tolist() if profile is not None else None
            item["result"]=json.loads(r["verdict"]) if r["verdict"] else None
            item.pop("verdict")
            item["answer"]=item.pop("label")
            item["names"]=self.labels(db,item["task"])
            if item["task"]=="passage":
                if item["result"]:
                    import morphology
                    item["construction"]=morphology.rank(item["result"],item["names"])
                    examples=[(r["label"],json.loads(r["signal"])) for r in db.execute(
                        "SELECT label,signal FROM trials WHERE task='passage' AND mode='train' AND error IS NULL AND id<?",
                        (int(uid),))]
                    item["magnitudes"]=scanpath.spectral_ranking(item["signal"],examples)
                sequence.explain(item["signal"],item["result"],item["names"])
            return item

    def forget(self,uid):
        with self.db() as db:
            db.execute("DELETE FROM trials WHERE id=? AND task!='blind100'",(int(uid),))
            db.execute("DELETE FROM pilot_batches WHERE batch NOT IN (SELECT batch FROM trials)")
            db.execute("DELETE FROM notes WHERE batch NOT IN (SELECT batch FROM trials)")

    def clear_note(self,batch):
        with self.db() as db:
            db.execute("DELETE FROM notes WHERE batch=?",(batch,))

    def notes(self,db):
        items=[]
        for r in db.execute("SELECT * FROM notes ORDER BY rowid DESC"):
            rows=db.execute("SELECT happened,task,signal FROM trials WHERE batch=?",(r["batch"],)).fetchall()
            if not rows:
                continue
            probes=json.loads(r["probes"])
            signals=[json.loads(x["signal"]) for x in rows if x["signal"] and x["task"]=="letter"]
            items.append(dict(batch=r["batch"],happened=rows[0]["happened"],rating=r["rating"],energy=r["energy"],
                task=rows[0]["task"],probes=probes,**cognition.summarize(probes,signals)))
        return items

    def state(self):
        with self.db() as db:
            result={"fields":alphabet.FIELDS,"history":[],"notes":self.notes(db)}
            result["comparison"]=cognition.compare(result["notes"])
            for task in MODELS:
                samples=defaultdict(list)
                bank=self.bank(db,task)
                if task=="letter":
                    result["pilot"]=augment.summary(db,bank)
                for k,s in bank:
                    samples[k].append(s)
                labels=self.labels(db,task)
                stats={k:dict(n=len(samples[k]),facial=sum(bool(s.get("face")) for s in samples[k]),
                              profile=alphabet.profile(samples[k])
                              if task=="letter" else {}) for k in labels}
                tests=[(r[0],json.loads(r[1]) if r[1] else None) for r in db.execute(
                    """SELECT label, verdict FROM trials WHERE mode='test' AND task=?
                       AND batch NOT IN (SELECT batch FROM pilot_batches)""",(task,))]
                valid=[(k,v) for k,v in tests if v]
                called=[(k,v) for k,v in valid if v["choice"] is not None]
                paired=[(k,v) for k,v in valid if v.get("combined",{}).get("available")]
                optical=[(k,v) for k,v in valid if v.get("optical")]
                ordered=[(k,v) for k,v in valid if v.get("relative")]
                comparisons=[(k,v["evidence"]) for k,v in valid if v.get("evidence")]
                result[task]=dict(labels=labels,stats=stats,examples=sum(x["n"] for x in stats.values()),
                    ready=sum(x["n"]>=2 for x in stats.values()),total=len(tests),valid=len(valid),
                    called=len(called),correct=sum(v["choice"]==k for k,v in called),
                    paired=len(paired),paired_gaze=sum(v["choice"]==k for k,v in paired),
                    paired_face=sum(v["combined"]["choice"]==k for k,v in paired),
                    pairedOptics=len(optical),opt_gaze=sum(v["ranking"][0]["id"]==k for k,v in optical),
                    ordered=len(ordered),order_hits=sum(v["relative"][0]["id"]==k for k,v in ordered),
                    reference_hits=sum(v["ranking"][0]["id"]==k for k,v in ordered),
                    opt_joint=sum(v["optical"]["top"]==k for k,v in optical),
                    geometry_trials=len(comparisons),geometry_hits=sum(v["top"]==k for k,v in comparisons),
                    effects={g:sum(int(v["top"]==k)-int(v["without"][g]==k)
                                   for k,v in comparisons if g in v["without"])
                             for g in (comparisons[-1][1]["without"] if comparisons else {})},
                    top1=sum(v["ranking"][0]["id"]==k for k,v in valid),
                    chance=sum(1/len(v["ranking"]) for _,v in valid)/len(valid) if valid else None)
            for r in db.execute("""SELECT id,happened,batch,task,mode,label,error,verdict,
                                   batch IN (SELECT batch FROM pilot_batches) AS pilot
                                   FROM trials WHERE task NOT IN ('motion','blind100') ORDER BY id DESC"""):
                item=dict(r)
                v=item.pop("verdict")
                if v:
                    pred=json.loads(v)
                    item.update(choice=pred["choice"],time=pred["inference_ms"])
                    if item["pilot"]:
                        item.update(top=pred["ranking"][0]["id"],baseline=pred["baseline"])
                result["history"].append(item)
        return result
