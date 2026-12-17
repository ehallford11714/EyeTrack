"""Dedicated local PostgreSQL cluster for EyeTrack. Never modifies a Windows service."""
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile


def bins():
    override=os.environ.get("EYETRACK_PG_BIN")
    candidates=[Path(override)] if override else []
    if os.name=="nt":
        base=Path(os.environ.get("ProgramFiles","C:/Program Files"))/"PostgreSQL"
        candidates.extend(base/str(v)/"bin" for v in range(20,13,-1))
    if shutil.which("pg_ctl"):
        candidates.append(Path(shutil.which("pg_ctl")).parent)
    for p in candidates:
        if (p/("initdb.exe" if os.name=="nt" else "initdb")).is_file():
            return p
    raise RuntimeError("Install PostgreSQL 18 or point EYETRACK_PG_BIN at its bin folder.")


def secret(path,new):
    """Keep the random cluster password bound to the current Windows account."""
    if os.name!="nt":
        if new:
            with path.open("xb") as f:
                os.chmod(path,0o600)
                f.write(secrets.token_hex(36).encode())
        return path.read_text()
    import ctypes as ct
    from ctypes.wintypes import DWORD
    class Blob(ct.Structure):
        _fields_=[("size",DWORD),("ptr",ct.c_void_p)]
    def transform(b,protect):
        raw=ct.create_string_buffer(b)
        inp=Blob(len(b),ct.addressof(raw))
        out=Blob()
        lib=ct.windll.crypt32
        fn=lib.CryptProtectData if protect else lib.CryptUnprotectData
        if not fn(ct.byref(inp),None,None,None,None,1,ct.byref(out)):
            raise OSError("Windows could not access the local database key.")
        try:
            return ct.string_at(out.ptr,out.size)
        finally:
            ct.windll.kernel32.LocalFree(ct.c_void_p(out.ptr))
    if new:
        with path.open("xb") as f:
            f.write(transform(secrets.token_bytes(36),True))
    return transform(path.read_bytes(),False).hex()


class Cluster:
    def __init__(self,folder):
        import psycopg
        self.bin=bins()
        self.home=Path(folder).resolve()/"postgres"
        self.home.mkdir(parents=True,exist_ok=True)
        self.data=self.home/"cluster"
        key=self.home/"private.key"
        if not key.exists() and (self.data/"PG_VERSION").exists():
            raise ValueError("Existing database key missing. Restore the original key.")
        self.password=secret(key,not key.exists())
        portfile=self.home/"port"
        if not portfile.exists():
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1",55439))
                except OSError:
                    s.bind(("127.0.0.1",0))
                portfile.write_text(str(s.getsockname()[1]),encoding="ascii")
        self.port=int(portfile.read_text(encoding="ascii"))
        if not 1024<=self.port<=65535:
            raise ValueError("Invalid EyeTrack database port.")
        if not (self.data/"PG_VERSION").exists():
            with tempfile.TemporaryDirectory(dir=self.home) as temp:
                pw=Path(temp)/"init"
                pw.write_text(self.password+"\n",encoding="ascii")
                self.command("initdb","-D",str(self.data),"-U","eyetrack_owner",
                             "--pwfile="+str(pw),"-A","scram-sha-256","--no-locale","-E","UTF8")
        self.started=False
        if self.command("pg_ctl","-D",str(self.data),"status",check=False).returncode!=0:
            self.command("pg_ctl","-D",str(self.data),"-l",str(self.home/"engine.log"),
                         "-o",f"-h 127.0.0.1 -p {self.port} -c shared_buffers=32MB -c max_connections=20",
                         "-w","-t","30","start")
            self.started=True
        try:
            with self.connect("postgres",admin=True,autocommit=True) as db:
                if not db.execute("SELECT 1 FROM pg_database WHERE datname='eyetrack'").fetchone():
                    db.execute("CREATE DATABASE eyetrack")
                if not db.execute("SELECT 1 FROM pg_roles WHERE rolname='eyetrack_app'").fetchone():
                    from psycopg import sql
                    db.execute(sql.SQL("CREATE ROLE eyetrack_app LOGIN PASSWORD {}").format(
                        sql.Literal(self.application_password())))
            with self.connect(admin=True) as db:
                db.execute("CREATE SCHEMA IF NOT EXISTS studio AUTHORIZATION eyetrack_app")
            with self.connect() as db:
                db.execute((Path(__file__).parent/"schema.sql").read_text(encoding="utf8"))
        except Exception:
            self.stop()
            raise

    def application_password(self):
        import hmac
        return hmac.digest(self.password.encode(),b"eyetrack_app/v1","sha256").hex()

    def connect(self,name="eyetrack",admin=False,autocommit=False):
        import psycopg
        return psycopg.connect(host="127.0.0.1",port=self.port,dbname=name,
            user="eyetrack_owner" if admin else "eyetrack_app",
            password=self.password if admin else self.application_password(),
            connect_timeout=4,autocommit=autocommit,application_name="EyeTrack")

    def command(self,program,*args,check=True):
        exe=self.bin/(program+(".exe" if os.name=="nt" else ""))
        # A detached postgres on Windows may inherit an output pipe. Do not
        # wait for EOF on a handle belonging to the long-running server.
        detached=program=="pg_ctl" and "start" in args
        stream=subprocess.DEVNULL if detached else subprocess.PIPE
        result=subprocess.run([str(exe),*args],stdin=subprocess.DEVNULL,
                              stdout=stream,stderr=stream,timeout=180 if program=="initdb" else 75,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if result.returncode and check:
            raise RuntimeError(program+" failed. "+(result.stderr or b"Check postgres/engine.log.").decode(errors="replace")[-450:])
        return result

    def stop(self):
        if self.started:
            self.command("pg_ctl","-D",str(self.data),"-w","-t","25","-m","fast","stop",check=False)
            self.started=False

    def sync(self,rows,demo):
        from psycopg.types.json import Jsonb
        with self.connect() as db:
            db.execute("SELECT pg_advisory_xact_lock(7265319)")
            present=dict(db.execute("SELECT trial_id,checksum FROM studio.trials"))
            ids={r["id"] for r in rows}
            stale=list(set(present)-ids)
            if stale:
                db.execute("DELETE FROM studio.trials WHERE trial_id=ANY(%s)",(stale,))
            for row in rows:
                i=row["id"]
                if present.get(i)==row["checksum"]:
                    continue
                db.execute("DELETE FROM studio.trials WHERE trial_id=%s",(i,))
                signal=row["signal"] or {}
                db.execute("""INSERT INTO studio.trials
                    (trial_id, captured_at, batch, task, mode, target, checksum, signal, face, verdict, rejection)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (i,row["happened"],row["batch"],row["task"],row["mode"],row["target"],
                     row["checksum"],Jsonb({k:v for k,v in signal.items() if k!="face"}),
                     Jsonb(signal["face"]) if signal.get("face") else None,
                     Jsonb(row["verdict"]) if row["verdict"] else None,row["error"]))
                events=signal.get("events",[])
                if "features" in signal:
                    f=signal["features"]
                    events=[dict(t=f["latency"],duration=f["travel"],kind="outbound",angle=f["angle"],
                                 jump=f["amplitude"],velocity=f["velocity"]),
                            dict(t=950+f["return_latency"],duration=f["return_travel"],kind="return",
                                 angle=f["return_angle"],jump=f["return_travel"]*f["return_velocity"]/1000,
                                 velocity=f["return_velocity"])]
                for j,e in enumerate(events):
                    if row["task"] in ("motion","blind100"):
                        db.execute("""INSERT INTO studio.saccades
                          (trial_id,ordinal,start_ms,span_ms,kind,angle_deg,amplitude_eye_widths,speed_eye_widths_s)
                          VALUES (%s,%s,%s,%s,'iris',%s,%s,%s)""",
                          (i,j,e["start"],e["span"],e["angle"],e["amplitude"],e["speed"]))
                    elif e.get("jump") is not None:
                        db.execute("""INSERT INTO studio.saccades
                          (trial_id, ordinal, start_ms, span_ms, kind, angle_deg, amplitude_px, speed_px_s)
                          VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                          (i,j,e["t"]-e.get("gap",0),e.get("gap",e["duration"]),e["kind"],
                           e["angle"],e["jump"],e["velocity"]))
            db.execute("""INSERT INTO studio.demonstrations(seed,payload) VALUES(1,%s)
                         ON CONFLICT(seed) DO UPDATE SET payload=excluded.payload
                         WHERE studio.demonstrations.payload IS DISTINCT FROM excluded.payload""",(Jsonb(demo),))
            count,faces=db.execute("SELECT count(*),count(face) FROM studio.trials").fetchone()
            movements=db.execute("SELECT count(*) FROM studio.saccades").fetchone()[0]
        return dict(postgres=True,port=self.port,trials=count,faces=faces,saccades=movements)
