"""Durable file and local PostgreSQL views of the SQLite trial journal."""
from pathlib import Path
import hashlib
import json
import re
import os
import threading
import uuid
from memory import encode
from seed import demo


def atomic_json(target,content):
    raw=content.encode("utf8")
    if target.is_file() and target.read_bytes()==raw:
        return
    tmp=target.with_name("."+target.name+"-"+uuid.uuid4().hex+".tmp")
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,target)


class Archive:
    def __init__(self,store,postgres):
        self.store=store
        self.folder=store.path.parent
        self.pg=None
        self.requested=postgres
        self.demo=demo()
        self.lock=threading.Lock()
        self.status={"postgres":False,"files":0,"requested":postgres}
        self.sync()

    def snapshot(self):
        rows=[]
        with self.store.db() as db:
            db.execute("BEGIN")
            labels=self.store.labels(db,"passage")
            for r in db.execute("SELECT * FROM trials ORDER BY id"):
                row=dict(r)
                row["signal"]=json.loads(row["signal"]) if row["signal"] else None
                row["verdict"]=json.loads(row["verdict"]) if row["verdict"] else None
                row["target"]=labels.get(row["label"],row["label"])
                row["checksum"]=hashlib.sha256(encode(row).encode("utf8")).hexdigest()
                rows.append(row)
        return rows

    def sync(self):
        with self.lock:
            info={"postgres":False,"requested":self.requested,"files":0}
            try:
                rows=self.snapshot()
                traces=self.folder/"traces"
                traces.mkdir(exist_ok=True)
                atomic_json(self.folder/"seed-1.json",encode(self.demo))
                wanted=set()
                for r in rows:
                    name="trial-"+str(r["id"])+"-"+r["batch"]+".json"
                    wanted.add(name)
                    atomic_json(traces/name,encode(r))
                # Only remove files previously exported by this journal. Leave
                # unrecognized or edited files untouched.
                manifest=traces/".journal.json"
                hashes={f"trial-{r['id']}-{r['batch']}.json":hashlib.sha256(
                    encode(r).encode("utf8")).hexdigest() for r in rows}
                if manifest.exists():
                    old=json.loads(manifest.read_text(encoding="utf8"))
                    for name,digest in old.items():
                        if name in wanted or not re.fullmatch(r"trial-\d+-[0-9a-f]{16}\.json",name):
                            continue
                        p=traces/name
                        if p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==digest:
                            p.unlink()
                atomic_json(manifest,encode(hashes))
                info["files"]=len(rows)
                if self.requested:
                    if self.pg is None:
                        from pgstore import Cluster
                        self.pg=Cluster(self.folder)
                    info.update(self.pg.sync(rows,self.demo))
            except Exception as exc:
                if self.pg is not None:
                    try:
                        self.pg.stop()
                    except Exception:
                        pass
                    self.pg=None
                info["error"]=("Sync pending. The local journal is still active. "
                               "Check the PostgreSQL installation and folder permissions.")
                # No queries, credentials, or participant data in diagnostic output.
                info["reason"]=type(exc).__name__
                if isinstance(exc,RuntimeError) and "Install PostgreSQL" in str(exc):
                    info["error"]=str(exc)
            self.status=info
            return info

    def close(self):
        if self.pg:
            self.pg.stop()
