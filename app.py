"""EyeTrack application. A private, loopback-only UI and SQLite service."""
import argparse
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
from memory import Memory,encode

ROOT=Path(__file__).resolve().parent


class Service:
    def __init__(self,folder):
        self.store=Memory(folder/"eyetrack.sqlite3")
        self.job={"active":False}
        self.lock=threading.RLock()
        self.last_seen=time.monotonic()

    def handle(self,action,p):
        if action=="status":
            return self.job
        if action=="state":
            return self.store.state()
        if action=="trial":
            return self.store.detail(p["id"])
        if action=="geometry":
            record=None
            if p.get("id") is not None:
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
                        names={},description="Simulated outward and return movements")
        with self.lock:
            if self.job.get("active"):
                raise ValueError("Finish the current webcam session first.")
            if action=="passage":
                return {"id":self.store.add_passage(p["text"])}
            if action=="infer":
                return {"id":self.store.infer_csv(p["task"],p["csv"])}
            if action=="forget":
                self.store.forget(p["id"])
                return {}
            if action=="clear_note":
                self.store.clear_note(p["batch"])
                return {}
            if action=="start":
                config={k:p.get(k) for k in ("task","mode","selected","device","probe","rating","energy")}
                self.store.schedule(config["task"],config["mode"],config["selected"])
                if type(config["device"]) is not int or config["device"] not in range(6):
                    raise ValueError("Choose a camera from 0 to 5.")
                if config["rating"] is not None and config["rating"] not in range(1,6):
                    raise ValueError("Choose a valid rating or skip.")
                config["db"]=str(self.store.path)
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
            return self.send_body("{}","application/json",403)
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


def server(folder,port=0):
    http=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    http.hostport="127.0.0.1:"+str(http.server_port)
    http.token=secrets.token_hex(32)
    http.service=Service(folder)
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


def main():
    parser=argparse.ArgumentParser(description="EyeTrack local dashboard")
    parser.add_argument("--port",type=int,default=0)
    parser.add_argument("--no-open",action="store_true")
    parser.add_argument("--data",type=Path,default=ROOT/"local_data")
    args=parser.parse_args()
    with server(args.data,args.port) as http:
        url="http://"+http.hostport+"/"
        if sys.stdout:
            print(url,flush=True)
        if not args.no_open:
            open_window(url)
        http.timeout=2
        try:
            while args.no_open or http.service.job.get("active") or time.monotonic()-http.service.last_seen<180:
                http.handle_request()
        except KeyboardInterrupt:
            pass


if __name__=="__main__":
    main()
