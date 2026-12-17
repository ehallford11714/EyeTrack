"""No participant data. Test the full protocol on synthetic movement streams."""
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import app
import blind
import blind_engine
import blind_capture
import motion
import zero
from test_motion import stream


class Protocol(unittest.TestCase):
    def test_plan_balance_and_text_controls(self):
        self.assertEqual(len(set(blind.TEXTS)),10)
        for i,s in enumerate(blind.TEXTS):
            self.assertEqual(len(s.split()),20)
            self.assertFalse(set(motion.normalize(s).split())-set(zero.language().vocab))
            for layout in range(10):
                first,second=[blind.stimulus(dict(target=j,layout=layout)) for j in (i,i^1)]
                self.assertEqual([list(map(len,r.split())) for r in first["lines"]],
                                 [list(map(len,r.split())) for r in second["lines"]])
        for seed in range(12):
            plan=blind.schedule(random.Random(seed))
            self.assertEqual(len(plan),100)
            self.assertEqual(len({(r["target"],r["layout"]) for r in plan}),100)
            for start in range(0,100,10):
                for key in ("layout","target"):
                    self.assertEqual({r[key] for r in plan[start:start+10]},set(range(10)))
            for i in range(100):
                selected=blind.fold(plan,i)
                self.assertTrue(all(j//10!=i//10 and plan[j]["layout"]!=plan[i]["layout"] for j in selected))
                np.testing.assert_array_equal(np.bincount([plan[j]["target"] for j in selected]),np.full(10,8))

    def test_blind_boundary(self):
        s=motion.measurements(stream())
        a=motion.stream_from(s["events"])
        with patch.object(zero,"predict",wraps=zero.predict) as model:
            rec=blind_engine.freeze(a)
            self.assertEqual(len(model.call_args.args),1)
            self.assertEqual(model.call_args.kwargs,{"details":False})
            self.assertEqual(model.call_args.args[0].shape,(len(s["events"]),5))
        self.assertEqual(blind_engine.digest(rec,a),rec["digest"])
        self.assertNotEqual(blind_engine.digest(dict(rec,text="another guess"),a),rec["digest"])
        self.assertEqual(blind_engine.freeze(a),rec)
        truth=motion.normalize(blind.TEXTS[0])
        correct=blind.grade(dict(rec,text=truth),0)
        self.assertTrue(correct["text"]["exact"])
        self.assertEqual(correct["text"]["edits"],0)
        self.assertEqual(correct["text"]["char_edits"],0)
        self.assertGreater(blind.grade(dict(rec,text=truth),1)["text"]["edits"],0)

    def test_100_readings_no_training_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            svc=app.Service(Path(temp))
            self.assertIsNone(svc.handle("blind",{})["uid"])
            uid=blind.prepare(svc.store)
            with self.assertRaises(ValueError):
                blind.prepare(svc.store,uid,True)
            for b in range(10):
                block=blind.next_block(svc.store,uid)
                self.assertEqual(len(block),10)
                for i,_ in block:
                    self.assertIsNone(blind.submit(svc.store,uid,i,stream(100+i),str(b)))
                summary=svc.handle("blind",{})
                if b<9:
                    self.assertNotIn("overall",summary)
                    for k in ("target","reference","layout","match","text","grade"):
                        self.assertNotIn(k,summary["results"][-1])
            self.assertTrue(summary["complete"])
            self.assertFalse(blind.next_block(svc.store,uid))
            self.assertEqual(summary["n"],100)
            self.assertEqual(summary["first"]["n"],10)
            self.assertEqual(summary["overall"]["n"],100)
            self.assertTrue(all(s["n"]==10 for s in summary["by_layout"]+summary["by_passage"]))
            self.assertEqual(len(set(x["digest"] for x in summary["results"])),100)
            self.assertFalse(svc.store.state()["history"])
            self.assertFalse(svc.store.motion_state()["history"])
            self.assertEqual(svc.store.state()["passage"]["examples"],0)
            self.assertEqual(svc.archive.sync()["files"],100)
            new=blind.prepare(svc.store,uid,True)
            self.assertNotEqual(uid,new)
            self.assertEqual(svc.handle("blind",dict(uid=uid))["overall"],summary["overall"])
            svc.handle("erase_blind",dict(uid=uid))
            self.assertEqual(svc.archive.status["files"],0)
            self.assertEqual(svc.handle("blind",{})["uid"],new)

    def test_pause_and_retry(self):
        with tempfile.TemporaryDirectory() as root:
            svc=app.Service(Path(root))
            uid=blind.prepare(svc.store)
            plan=blind.next_block(svc.store,uid)
            self.assertTrue(blind.submit(svc.store,uid,0,[],"session"))
            self.assertEqual(blind.next_block(svc.store,uid),plan)
            self.assertIsNone(blind.submit(svc.store,uid,0,stream(),"session"))
            self.assertTrue(blind.submit(svc.store,uid,1,stream(),"session"))
            svc=app.Service(Path(root))
            self.assertEqual(blind.prepare(svc.store,uid),uid)
            self.assertEqual(blind.next_block(svc.store,uid),plan[1:])
            self.assertEqual(svc.handle("blind",{})["attempts"],3)
            self.assertEqual(svc.handle("blind",{})["n"],1)
            with self.assertRaises(ValueError):
                blind.submit(svc.store,uid,0,stream(55),"stale")
            with self.assertRaises(ValueError):
                svc.handle("trial",{"id":2})
            svc.handle("forget",{"id":2})
            self.assertEqual(svc.handle("blind",{})["n"],1)
            self.assertEqual(len(list((Path(root)/"traces").glob("trial-*.json"))),3)

    def test_camera_workflow_with_synthetic_reader(self):
        clock=SimpleNamespace(t=10.,i=0,pages=0)
        view=SimpleNamespace(start=False,cancel=False,canvas=SimpleNamespace(delete=lambda *_:None),
                             label=lambda *_:None,preview=lambda *_:None,dot=lambda *_:None)
        def page(stimulus):
            self.assertTrue(stimulus["lines"])
            clock.i=0
            clock.pages+=1
            clock.trace=stream(clock.pages)
        view.page_text=page
        def ready(number,error):
            self.assertIsNone(error)
            self.assertEqual(number,1+clock.pages)
        view.ready=ready
        def frame():
            clock.t+=.032
            clock.i+=1
            if clock.i==(10 if clock.pages==0 else 117) or clock.i==108:
                view.start=True
            if clock.t>100:
                raise AssertionError("Camera loop did not terminate")
            _,u,v=clock.trace[clock.i%135]
            return clock.t,SimpleNamespace(status="ok",u=u,v=v)
        clock.trace=stream(0)
        camera=SimpleNamespace(buffer=SimpleNamespace(pop=frame),close=lambda:None)
        tracker=SimpleNamespace(read=lambda x:x,close=lambda:None)
        root=SimpleNamespace(update=lambda:None,update_idletasks=lambda:None,destroy=lambda:None)
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(blind_capture,
                tk=SimpleNamespace(Tk=lambda:root),Camera=lambda _:camera,Reader=lambda _:view,
                tracker=lambda _:tracker,time=SimpleNamespace(perf_counter=lambda:clock.t)):
            store=app.Memory(Path(tmp)/"test.db")
            uid=blind.prepare(store)
            result=blind_capture.run(store,dict(uid=uid,device=0),lambda **kw:None)
            self.assertTrue(result["finished"])
            self.assertEqual(result["saved"],10)
            self.assertEqual(blind.summary(store)["n"],10)

    @unittest.skipUnless(os.environ.get("EYETRACK_TEST_POSTGRES")=="1","Enable temporary PostgreSQL integration")
    def test_pg_blind(self):
        with tempfile.TemporaryDirectory() as temp:
            svc=app.Service(Path(temp),True)
            try:
                uid=blind.prepare(svc.store)
                blind.submit(svc.store,uid,0,stream(),"test")
                self.assertTrue(svc.archive.sync()["postgres"])
                with svc.archive.pg.connect() as db:
                    row=db.execute("SELECT signal, verdict FROM studio.trials WHERE task='blind100'").fetchone()
                    self.assertIn("grade",row[1])
                    self.assertEqual(row[0]["study"]["index"],0)
                    self.assertEqual(svc.archive.status["saccades"],len(row[0]["events"]))
                svc.handle("erase_blind",dict(uid=uid))
                self.assertEqual(svc.archive.status["saccades"],0)
            finally:
                svc.archive.close()
