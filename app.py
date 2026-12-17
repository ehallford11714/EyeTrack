"""Loopback EyeTrack UI, local journal, file archive and PostgreSQL."""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from urllib.parse import urlsplit
import alphabet
import scanpath
import codec
import sequence
import geometry
import motion
from storage import Archive
from memory import Memory,encode
import blind

ROOT=Path(__file__).resolve().parent


class Service:
    def __init__(self,folder,postgres=False):
        self.store=Memory(folder/"eyetrack.sqlite3")
        self.archive=Archive(self.store,postgres)
        self.job={"active":False}
        self.lock=threading.RLock()
        self.last_seen=time.monotonic()

    def handle(self,action,p):
        if action=="status":
            return self.job
        if action=="state":
            return dict(self.store.state(),storage=self.archive.status)
        if action=="seed":
            return self.archive.demo
        if action=="study":
            return json.loads((ROOT/"results.json").read_text("utf8"))
        if action=="blind":
            return blind.summary(self.store,p.get("uid"))
        if action=="optics":
            import optics
            return optics.demo()
        if action=="benchmark":
            return json.loads((ROOT/"comparison.json").read_text("utf8"))
        if action=="angular":
            import trajectory_engine
            return trajectory_engine.predict(ROOT/"angular.npz",trajectory_engine.parse_csv(p["csv"]))
        if action=="motion":
            return self.store.motion_state(p.get("id"))
        if action=="reanalyze":
            import zero
            with self.store.db() as db:
                row=db.execute("SELECT signal FROM trials WHERE id=? AND task='passage' AND error IS NULL",
                               (int(p["id"]),)).fetchone()
            if row is None:
                raise ValueError("Choose a saved passage trial.")
            a=zero.archived(json.loads(row["signal"]))
            result=zero.predict(a)
            return dict(result=result,count=len(a),left=int(motion.backwards(a).sum()),
                        turns=int(motion.reversals(a).sum()))
        if action=="trial":
            return self.store.detail(p["id"])
        if action=="geometry":
            record=None
            if p.get("id")=="seed":
                record=dict(matrix=self.archive.demo["matrix"],rmse_px=self.archive.demo["methods"]["legacy"]["native_rmse"])
            elif p.get("id") is not None:
                record=self.store.detail(p["id"])["signal"]
                if not record:
                    raise ValueError("No valid signal for that trial.")
            return geometry.build(p,record)
        if action=="demo":
            if p.get("task")=="passage":
                demo=scanpath.example()
                codec.visualize(demo["signal"])
                sequence.explain(demo["signal"],demo["result"],demo["names"])
                return dict(task="passage",**demo)
            sample=codec.visualize(alphabet.extract(alphabet.simulated(9)))
            return dict(mode="demo",task="letter",signal=sample,result=None,answer=None,
                        trajectory100=alphabet.trajectory100(sample).round(4).tolist(),
                        names={},description="Simulated outward and return movements")
        with self.lock:
            if self.job.get("active"):
                raise ValueError("Finish the current webcam session first.")
            if action=="passage":
                return {"id":self.store.add_passage(p["text"])}
            if action=="motion_csv":
                uid=self.store.motion_save(motion.from_csv(p["csv"]),p["mode"])
                self.archive.sync()
                return {"id":uid}
            if action=="motion_label":
                self.store.motion_label(p["id"],p["text"])
                self.archive.sync()
                return {}
            if action=="infer":
                uid=self.store.infer_csv(p["task"],p["csv"])
                self.archive.sync()
                return {"id":uid}
            if action=="forget":
                self.store.forget(p["id"])
                self.archive.sync()
                return {}
            if action=="erase_blind":
                blind.erase(self.store,p["uid"])
                self.archive.sync()
                return {}
            if action=="sync":
                return self.archive.sync()
            if action=="clear_note":
                self.store.clear_note(p["batch"])
                return {}
            if action=="start":
                config={k:p.get(k) for k in ("task","mode","selected","device","probe","rating","energy","facial")}
                if config["task"]==blind.TASK:
                    config=dict(task=blind.TASK,mode="test",device=config["device"],rating=None)
                elif config["task"]=="pilot":
                    import augment
                    limit=p.get("limit",26)
                    augment.plan(self.store,limit)
                    config=dict(task="pilot",mode="test",device=config["device"],limit=limit,rating=None,
                                wait_for_reader=p.get("wait_for_reader") is True)
                elif config["task"]=="motion":
                    if config["mode"] not in ("zero","train","infer") or p.get("seconds") not in (15,30,60,90):
                        raise ValueError("Invalid reading settings.")
                    if config["mode"]=="infer" and self.store.motion_state()["training"]<motion.MIN_TEXTS:
                        raise ValueError("Label three practice passages or use zero-shot mode.")
                    config=dict(task="motion",mode=config["mode"],device=config["device"],
                                seconds=p["seconds"],rating=None)
                elif config["task"]=="optics":
                    config=dict(task="optics",mode="check",device=config["device"],rating=None)
                else:
                    self.store.schedule(config["task"],config["mode"],config["selected"])
                config["optics"]=config["task"]!="pilot" and p.get("optics") is True
                config["quick"]=p.get("quick") is True
                if type(config["device"]) is not int or config["device"] not in range(6):
                    raise ValueError("Choose a camera from 0 to 5.")
                if config["rating"] is not None and config["rating"] not in range(1,6):
                    raise ValueError("Choose a valid rating or skip.")
                config["db"]=str(self.store.path)
                if config["task"]==blind.TASK:
                    config["optics"]=False
                    config["uid"]=blind.prepare(self.store,p.get("uid"),p.get("new") is True)
                self.job={"active":True,"phase":"opening","percent":0}
                threading.Thread(target=self.worker,args=(config,),daemon=True).start()
                return self.job
        raise ValueError("Unknown command.")

    def worker(self,config):
        outcome={"phase":"error","error":"Camera stopped. Check the webcam and try again."}
        try:
            interpreter=Path(sys.executable)
            if interpreter.name.lower()=="pythonw.exe":
                interpreter=interpreter.with_name("python.exe")
            with subprocess.Popen([str(interpreter),"-u",str(ROOT/"experiment.py")],cwd=ROOT,
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                    text=True,encoding="utf8",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
                proc.stdin.write(encode(config)+"\n")
                proc.stdin.close()
                for line in proc.stdout:
                    if line.startswith("EYE "):
                        msg=json.loads(line[4:])
                        if msg.get("phase") in ("done","error"):
                            outcome=msg
                        else:
                            self.job={"active":True,**msg}
        except Exception as exc:
            outcome={"phase":"error","error":str(exc)}
        finally:
            if config["task"]==blind.TASK:
                outcome["blind"]=True
            if outcome["phase"]=="done" or config["task"]==blind.TASK:
                self.archive.sync()
            self.job={"active":False,**outcome}
            self.last_seen=time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send_body(self,body,kind="application/json",status=200):
        data=body.encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type",kind+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def trusted(self):
        return self.headers.get("Host")==self.server.hostport

    def do_GET(self):
        paths={"/":("index.html","text/html"),"/ui.js":("ui.js","text/javascript"),
               "/motion.js":("motion.js","text/javascript"),
               "/optics.js":("optics.js","text/javascript"),
               "/blind.js":("blind.js","text/javascript"),
               "/review.html":("review.html","text/html"),
               "/signal.js":("signal.js","text/javascript"),
               "/mesh.js":("mesh.js","text/javascript"),
               "/style.css":("style.css","text/css")}
        path=urlsplit(self.path).path
        if not self.trusted() or path not in paths:
            return self.send_body("{}","application/json",404)
        name,kind=paths[path]
        doc=(ROOT/"web"/name).read_text("utf8")
        self.send_body(doc.replace("SESSION_TOKEN",self.server.token),kind)

    def do_POST(self):
        origin=self.headers.get("Origin")
        if (not self.trusted() or (origin and origin!="http://"+self.server.hostport)
                or not secrets.compare_digest(self.headers.get("X-EyeTrack",""),self.server.token)):
            self.send_body("{}","application/json",403)
            # Windows can reset a socket closed with an unread request body.
            # Discard only small, bounded bodies. Never parse an untrusted request.
            try:
                size=int(self.headers.get("Content-Length","0"))
                if 0<size<=8192:
                    self.connection.settimeout(.5)
                    self.rfile.read(size)
            except (OSError,ValueError):
                pass
            return
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=4000000:
                raise ValueError("Request too large or empty.")
            data=json.loads(self.rfile.read(length))
            if not isinstance(data,dict) or not self.path.startswith("/api/"):
                raise ValueError("Invalid request.")
            svc=self.server.service
            svc.last_seen=time.monotonic()
            result=svc.handle(self.path[5:],data)
            self.send_body(encode(result))
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            self.send_body(encode({"error":str(exc) or "Invalid request."}),status=400)
        except Exception:
            self.send_body(encode({"error":"Local service error. Check folder access and retry."}),status=500)


def server(folder,port=0,postgres=False):
    http=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    http.hostport="127.0.0.1:"+str(http.server_port)
    http.token=secrets.token_hex(32)
    http.service=Service(folder,postgres)
    return http


def open_window(url):
    if os.name=="nt":
        for base,sub in [("PROGRAMFILES(X86)","Microsoft/Edge/Application/msedge.exe"),
                         ("PROGRAMFILES","Google/Chrome/Application/chrome.exe")]:
            exe=Path(os.getenv(base,""))/sub
            if exe.is_file():
                subprocess.Popen([str(exe),"--app="+url,"--window-size=1360,940","--no-first-run"])
                return
    webbrowser.open(url)


def reserve_dashboard(folder,fragment):
    """A Windows file lock prevents two launchers managing the same cluster."""
    import msvcrt
    folder.mkdir(parents=True,exist_ok=True)
    handle=(folder/"studio.lock").open("a+b")
    portfile=folder/"studio.port"
    for _ in range(200):
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            portfile.write_text("",encoding="ascii")
            return handle
        except OSError:
            pass
        try:
            port=int(portfile.read_text(encoding="ascii"))
            if 1024<=port<=65535:
                client=http.client.HTTPConnection("127.0.0.1",port,timeout=1)
                try:
                    client.request("GET","/")
                    doc=client.getresponse().read(6400)
                finally:
                    client.close()
                if b"EyeTrack" in doc and b"/signal.js" in doc:
                    handle.close()
                    open_window(f"http://127.0.0.1:{port}/"+fragment)
                    return None
        except (ValueError,OSError,http.client.HTTPException):
            pass
        time.sleep(.25)
    handle.close()
    raise RuntimeError("The existing dashboard did not respond.")


def main():
    parser=argparse.ArgumentParser(description="EyeTrack local dashboard")
    parser.add_argument("--port",type=int,default=0)
    parser.add_argument("--no-open",action="store_true")
    parser.add_argument("--postgres",action="store_true",help="Use the private localhost EyeTrack database.")
    parser.add_argument("--seed",action="store_true",help="Open the reproducible decoder demo.")
    parser.add_argument("--motion",action="store_true",help="Open the unknown text experiment.")
    parser.add_argument("--bench",action="store_true",help="Open the research benchmark.")
    parser.add_argument("--blind",action="store_true",help="Open the 100-reading study.")
    parser.add_argument("--alphabet",action="store_true",help="Open the alphabet and augmented test.")
    parser.add_argument("--data",type=Path,default=ROOT/"local_data")
    args=parser.parse_args()
    fragment="#letter" if args.alphabet else "#blind" if args.blind else "#bench" if args.bench else "#motion" if args.motion else "#seed" if args.seed else ""
    lock=None
    if os.name=="nt" and args.postgres and not args.no_open:
        lock=reserve_dashboard(args.data,fragment)
        if lock is None:
            return
    with server(args.data,args.port,args.postgres) as http:
        url="http://"+http.hostport+"/"
        if lock:
            (args.data/"studio.port").write_text(str(http.server_port),encoding="ascii")
        if sys.stdout:
            print(url,flush=True)
        if not args.no_open:
            open_window(url+fragment)
        http.timeout=2
        try:
            while args.no_open or http.service.job.get("active") or time.monotonic()-http.service.last_seen<180:
                http.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            http.service.archive.close()
            if lock:
                (args.data/"studio.port").write_text("",encoding="ascii")
                lock.close()


if __name__=="__main__":
    main()
