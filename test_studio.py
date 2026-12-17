"""Camera-free integration and leakage checks for the EyeTrack local app."""
import http.client
import itertools
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
import alphabet
import app
import codec
import cognition
import experiment
import geometry
import scanpath
import sequence
from memory import Memory
from protocol import observation
from vision import Eye


def passage(lines,seed):
    rng=np.random.default_rng(seed)
    return [[t,200+160*int((t*lines/6000%1)*6)+rng.normal(0,14),
            360+(int(t*lines/6000)-(lines-1)/2)*168+rng.normal(0,12)]
            for t in range(0,6000,33)]


class Signals(unittest.TestCase):
    def test_viterbi_matches_exhaustive_search(self):
        unary=[[1.,.9],[0.,1.],[0.,1.]]
        steps=[np.array([[0.,-2.],[-2.,0.]]),np.array([[0.,-1.],[-1.,0.]])]
        path,score,gaps,alts=sequence.solve(unary,steps)
        brute=[]
        for seq in itertools.product(range(2),repeat=3):
            s=sum(unary[i][x] for i,x in enumerate(seq))
            brute.append((s+sum(steps[i][seq[i],seq[i+1]] for i in range(2)),seq))
        self.assertEqual(tuple(path),max(brute)[1])
        self.assertEqual(path,[1,1,1])
        self.assertNotEqual(path[0],int(np.argmax(unary[0])))
        self.assertAlmostEqual(score,max(brute)[0])
        for i,k in enumerate(path):
            alternative=max(v for v,seq in brute if seq[i]!=k)
            self.assertAlmostEqual(gaps[i],score-alternative)
        self.assertTrue(alts)

    def test_depth_is_not_present_in_front_matrix(self):
        pts=geometry.preset()
        mirror=[[x,y,1200-z] for x,y,z in pts]
        left=geometry.build(dict(points=pts))
        right=geometry.build(dict(points=mirror))
        self.assertEqual(left["front"],right["front"])
        self.assertNotEqual(left["side"],right["side"])
        self.assertGreater(np.abs(np.array(left["path"])-right["path"]).max(),100)
        full=geometry.build(dict(keep=9))
        self.assertLess(full["rmse3"],.001)
        self.assertLess(left["rmse3"],geometry.build(dict(keep=1))["rmse3"])
        self.assertLess(full["rmse3"],left["rmse3"])

    def test_mesh_valid_indices_and_recording_restriction(self):
        signal=alphabet.extract(alphabet.simulated(31))
        with self.assertRaises(ValueError):
            geometry.build(dict(mode="paired"),signal)
        for mode in ("speed","time","spectrum"):
            obj=geometry.build(dict(mode=mode),signal)
            verts,faces=np.array(obj["vertices"]),np.array(obj["faces"])
            self.assertTrue(np.isfinite(verts).all())
            self.assertEqual(faces.shape[1],3)
            self.assertLess(faces.max(),len(verts))
            self.assertGreaterEqual(faces.min(),0)
            self.assertIsNone(obj["rmse3"])

    def test_spectrum_roundtrip(self):
        p=np.array(alphabet.simulated(19))
        code,err=codec.encode(p[:,0],p[:,1:],codec.BINS)
        self.assertLess(err,.01)
        sparse,err=codec.encode(p[:,0],p[:,1:])
        self.assertLess(err,70)
        self.assertLessEqual(len(sparse["data"]),6*sparse["shape"][0])
        recon=codec.decode(json.loads(json.dumps(sparse)))
        np.testing.assert_allclose(recon[[0,-1]],[sparse["first"],sparse["last"]],atol=.01)
        self.assertTrue(np.any(np.imag(codec.dense(sparse))))

    def test_letter_measurements_and_rejections(self):
        s=alphabet.extract(alphabet.simulated(8))
        self.assertEqual(len(s["features"]),13)
        self.assertTrue(120000<s["latency_us"]<250000)
        self.assertTrue(15000<s["sample_gap_us"]<18000)
        self.assertLess(abs(s["features"]["angle"]),5)
        self.assertTrue(850<s["features"]["interval"]<1050)
        bad=[[t,300,360] for t in range(-400,1750,33)]
        with self.assertRaises(ValueError):
            alphabet.extract(bad)
        with self.assertRaises(ValueError):
            alphabet.extract(bad[::4])
        with self.assertRaises(ValueError):
            alphabet.extract([[1,2,3,4]]*30)

    def test_no_label_leakage_or_forced_choice(self):
        q=alphabet.extract(alphabet.simulated(99))
        bank=[(c,dict(q,key=c+str(i))) for c in alphabet.LETTERS for i in range(2)]
        result=alphabet.predict(q,bank)
        self.assertIsNone(result["choice"])
        self.assertEqual(len(result["ranking"]),26)
        with self.assertRaises(ValueError):
            alphabet.predict(q,bank[:-1])
        with self.assertRaises(ValueError):
            alphabet.predict(q,bank+[("A",q)])

    def test_csv_never_passes_text(self):
        text="ms,x,y,phase,answer\n100,12,10,fit,HIDDEN\n101,40,50,read,SECRET\n"
        self.assertEqual(scanpath.from_csv(text), [[101,40,50]])
        self.assertEqual(scanpath.from_csv(text.replace("SECRET","OTHER")),scanpath.from_csv(text))

    def test_known_path_and_letter_alignment(self):
        d=scanpath.example()
        self.assertEqual(d["result"]["choice"],2)
        sequence.explain(d["signal"],d["result"],d["names"])
        best=d["result"]["ranking"][0]["alignment"]
        self.assertTrue(best["sequences"])
        self.assertIn("·",best["mask"])
        self.assertTrue(any(e["kind"]=="return" for e in d["signal"]["events"]))
        self.assertTrue(all(e["velocity"] and e["jump"] for e in d["signal"]["events"][1:]))
        self.assertEqual(sequence.hypotheses([],"TEST")["supported"],0)

    def test_invalid_or_duplicate_trace(self):
        trace=passage(2,9)
        q=scanpath.extract(trace)
        with self.assertRaisesRegex(ValueError,"already"):
            scanpath.predict(q,[(1,q)])
        trace[30:80]=[[r[0],None,None] for r in trace[30:80]]
        with self.assertRaises(ValueError):
            scanpath.extract(trace)

    def test_projection_uses_same_geometry(self):
        order=[("B","B"),("Y","Y")]
        plan=experiment.build("letter",order,True)
        self.assertEqual(sum(s["phase"]=="probe" for s in plan["segments"]),6)
        rows=[]
        for s in plan["segments"]:
            s["onset_us"]=s["start_ms"]*1000
            # Use a uniform 40 Hz stream so successive identical trajectories
            # have the same sampling phase relative to both cues.
            for ms in np.arange(s["start_ms"],s["end_ms"],25):
                if ms>=s["end_ms"]-.0001:
                    continue
                x,y=s.get("x",300),s.get("y",360)
                if s["phase"]=="glyph":
                    x=900 if ms-s["start_ms"]>=200 else 300
                if s["phase"]=="anchor" and ms-s["start_ms"]<200:
                    x=900
                rows.append(observation(ms,Eye("ok",x/1200,y/720),plan))
        data=experiment.project(plan,rows,order)
        self.assertEqual([r[0] for r in data],["B","Y"])
        self.assertEqual(data[0][1],data[1][1])
        self.assertEqual(len(alphabet.extract(data[0][1])["features"]),13)
        plan["facial"]=True
        for r in rows:
            r["face"]=[5. if r["phase"]=="glyph" else 0.]+[0.]*9
        paired=experiment.project(plan,rows,order)
        self.assertEqual(paired[0][:3],data[0])
        self.assertEqual(paired[0][3]["discernible"],1)
        self.assertTrue(paired[0][3]["channels"][0]["visible"])

    def test_baseline_excludes_current_and_other_task(self):
        entry=dict(task="letter",latency_us=180000,latency_mad_us=23000,frame_us=33333,
                   n=12,correct=5,probes=[1]*6,reaction_us=450000,reaction_mad_us=60000,accuracy=83.3)
        new=dict(entry,latency_us=250000)
        self.assertEqual(cognition.compare([new,entry,entry,dict(entry,task="passage")]),{})
        self.assertEqual(cognition.compare([new,entry,entry,entry])["latency_us"]["delta"],70000)


class Persistence(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"db.sqlite3"
        self.db=Memory(self.path)

    def test_learn_reload_infer_and_forget(self):
        a,b,*_=self.db.state()["passage"]["labels"]
        trials=[(k,passage(n,seed),None) for n,k in enumerate([a,b],1) for seed in [1,2]]
        self.db.save("passage","train",trials)
        reopened=Memory(self.path)
        self.assertEqual(reopened.state()["passage"]["ready"],2)
        self.assertEqual(len(reopened.schedule("passage","test")),1)
        with patch.object(scanpath,"predict",wraps=scanpath.predict) as score:
            uid=reopened.save("passage","test",[(a,passage(2,3),None)],rating=4,energy=2)[0]
            self.assertNotIn("label",score.call_args.args[0])
            self.assertNotIn("rating",score.call_args.args[0])
        d=reopened.detail(uid)
        self.assertEqual(d["answer"],a)
        self.assertEqual(d["result"]["choice"],b)
        self.assertEqual(reopened.state()["passage"]["correct"],0)
        self.assertEqual(reopened.state()["passage"]["examples"],4)
        self.assertEqual(reopened.state()["notes"][0]["rating"],4)
        reopened.clear_note(d["batch"])
        reopened.forget(uid)
        with self.assertRaises(ValueError):
            reopened.detail(uid)
        csv="ms,x,y\n"+"\n".join(",".join(map(str,r)) for r in passage(1,33))
        out=reopened.detail(reopened.infer_csv("passage",csv))
        self.assertEqual(out["result"]["choice"],a)
        self.assertIsNone(out["answer"])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            reopened.infer_csv("passage",csv)

    def test_letter_training_and_state_separation(self):
        self.assertEqual(len(self.db.schedule("letter","train")),26)
        self.db.save("letter","train",[(c,alphabet.simulated(10*i+j),None)
                     for i,c in enumerate(alphabet.LETTERS) for j in (0,1)])
        self.assertEqual(len(self.db.schedule("letter","test")),26)
        uid=self.db.save("letter","test",[("C",alphabet.simulated(1002),None)],rating=2,energy=1,
                         probes=[{"correct":True,"rt_us":420100},{"correct":False,"rt_us":None}])[0]
        state=self.db.state()
        self.assertEqual(state["letter"]["examples"],52)
        self.assertEqual(state["letter"]["valid"],1)
        self.assertEqual(state["notes"][0]["missed"],1)
        self.assertAlmostEqual(state["letter"]["chance"],1/26)
        self.assertGreater(self.db.detail(uid)["result"]["inference_us"],0)

    def test_api_guard_and_synthetic_isolation(self):
        with app.server(Path(self.tmp.name)/"api") as s:
            threading.Thread(target=s.serve_forever,daemon=True).start()
            try:
                c=http.client.HTTPConnection("127.0.0.1",s.server_port,timeout=4)
                c.request("POST","/api/state",body="{}")
                self.assertEqual(c.getresponse().status,403)
                for action in ["demo","state"]:
                    c.request("POST","/api/"+action,body='{"task":"passage"}',headers={"X-EyeTrack":s.token})
                    r=c.getresponse()
                    self.assertEqual(r.status,200)
                    result=json.loads(r.read())
                self.assertFalse(result["history"])
                c.close()
            finally:
                s.shutdown()
