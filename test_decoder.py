"""Reproducible signal, face, inference and storage tests without camera access."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import alphabet
import app
import codec
import facial
import seed
import storage
from memory import Memory
from test_studio import passage


class Decoder(unittest.TestCase):
    def test_held_out_signal_does_not_reach_decoder(self):
        _,truth=seed.reference()
        code,_=seed.matrix()
        original=seed.evaluate(code,truth)
        truth[1::8]+=500
        altered=seed.evaluate(code,truth)
        for k,m in original.items():
            self.assertEqual(m["path"],altered[k]["path"])
            self.assertLess(m["hidden_rmse"],altered[k]["hidden_rmse"])
            self.assertEqual(m["count"],3*m["hz"]+1)
        self.assertLess(original["120"]["hidden_rmse"],original["linear"]["hidden_rmse"])
        self.assertLess(original["linear"]["hidden_rmse"],original["legacy"]["hidden_rmse"])

    def test_cubic_preserves_endpoints_extrema_and_source_grid(self):
        a=np.array([[0,7],[1,-1],[1,2],[4,5],[-2,5],[20,5]],float)
        for hz in [30,60,120,240]:
            factor=hz//30
            b=codec.interpolate(a,hz)
            np.testing.assert_allclose(b[::factor],a)
            for j in range(len(a)-1):
                segment=b[j*factor:(j+1)*factor]
                self.assertTrue((segment>=np.minimum(a[j],a[j+1])-1e-9).all())
                self.assertTrue((segment<=np.maximum(a[j],a[j+1])+1e-9).all())
        with self.assertRaises(ValueError):
            codec.interpolate(a,31)

    def test_all_bins_recovery(self):
        m,_=seed.matrix(9)
        _,xy=seed.reference()
        np.testing.assert_allclose(codec.upsample(m,120)[::4],xy[::8],atol=.01)

    def test_demo_separate_from_library(self):
        with tempfile.TemporaryDirectory() as root:
            svc=app.Service(Path(root))
            d=svc.handle("seed",{})
            self.assertEqual((d["source_count"],d["hidden"]),(91,630))
            g=svc.handle("geometry",dict(mode="time",id="seed",rate=120))
            self.assertEqual(len(g["path"]),361)
            self.assertEqual(svc.store.state()["history"],[])
            self.assertEqual(json.loads((Path(root)/"seed-1.json").read_text())["seed"],1)


def face(roll=4):
    rows=[dict(phase="fit",status="ok",face=[0.]*10,settled=True)]*35
    ref=facial.baseline(rows)
    return facial.summarize([dict(status="ok",face=[roll]+[0.]*9)]*35,ref)


class Facial(unittest.TestCase):
    def test_rotation_scale_and_translation(self):
        p=np.zeros((478,2))
        p[[33,263,1,105,159,13,14,291,61]]=[
            [-70,0],[70,0],[8,32],[-46,-20],[-45,-4],[0,58],[0,62],[25,58],[-25,58]]
        original=facial.measure(p)
        a=np.radians(9)
        rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        moved=facial.measure((p@rot)*1.5+[400,220])
        self.assertAlmostEqual(moved[0],9.)
        np.testing.assert_allclose(moved[1:],original[1:],atol=.001)
        self.assertIsNone(facial.measure(p*.1))

    def test_baseline_and_coverage_gates(self):
        self.assertEqual(face(0)["discernible"],0)
        self.assertEqual(face()["discernible"],1)
        self.assertIsNone(facial.baseline([]))
        self.assertIsNone(facial.summarize([dict(status="untracked")]*30,(np.zeros(10),facial.FLOORS)))
        self.assertIsNone(facial.summarize([dict(status="ok",face=[0.]*10)]*14,(np.zeros(10),facial.FLOORS)))

    def test_fallback_and_combined_prediction(self):
        q=face()
        gaze=dict(choice='a',ranking=[dict(id='a',distance=.35),dict(id='b',distance=1.)])
        bank=[('a',dict(face=q)),('b',dict(face=face(-5)))]*2
        self.assertFalse(facial.combine(gaze,q,bank[:-1],"passage")["available"])
        self.assertFalse(facial.combine(dict(gaze,choice=None),q,bank,"passage")["available"])
        self.assertFalse(facial.combine(gaze,face(0),bank,"passage")["available"])
        self.assertEqual(facial.combine(gaze,q,bank,"passage")["choice"],"a")

    def test_paired_results_persist(self):
        with tempfile.TemporaryDirectory() as folder:
            db=Memory(Path(folder)/"journal.db")
            a,b,*_=db.state()["passage"]["labels"]
            training=[(k,passage(n,i),None,face(n*3)) for n,k in enumerate([a,b],1) for i in [1,2]]
            db.save("passage","train",training)
            uid=db.save("passage","test",[(b,passage(2,3),None,face(6))])[0]
            d=Memory(db.path).detail(uid)
            self.assertTrue(d["result"]["combined"]["available"])
            self.assertTrue(d["signal"]["face_enabled"])
            self.assertEqual(db.state()["passage"]["paired"],1)
            self.assertEqual(db.state()["passage"]["examples"],4)


class Data(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.db=Memory(self.root/"journal.sqlite3")
        self.letter=self.db.save("letter","train",[("A",alphabet.simulated(1),None,face())])[0]
        first=next(iter(self.db.state()["passage"]["labels"]))
        self.pid=self.db.save("passage","train",[(first,passage(2,1),None)])[0]

    def test_file_sync_and_forget(self):
        store=storage.Archive(self.db,False)
        folder=self.root/"traces"
        self.assertEqual(store.status["files"],2)
        edited=next(folder.glob(f"trial-{self.letter}-*.json"))
        self.assertEqual(json.loads(edited.read_text())["signal"]["face"]["discernible"],1)
        edited.write_text("{}")
        self.db.forget(self.pid)
        self.db.forget(self.letter)
        self.assertEqual(store.sync()["files"],0)
        self.assertEqual(list(folder.glob("trial-*.json")),[edited])

    def test_unavailable_postgres_keeps_local_data(self):
        with patch("pgstore.Cluster",side_effect=RuntimeError("unavailable")):
            store=storage.Archive(self.db,True)
            self.assertFalse(store.status["postgres"])
            self.assertEqual(store.status["files"],2)
            self.assertTrue(self.db.detail(self.letter)["signal"])

    @unittest.skipUnless(os.environ.get("EYETRACK_TEST_POSTGRES")=="1","Enable temporary PostgreSQL integration")
    def test_postgres(self):
        for _ in range(2):
            store=storage.Archive(self.db,True)
            try:
                self.assertTrue(store.status["postgres"],store.status)
                s=store.sync()
                self.assertEqual((s["trials"],s["faces"]),(2,1))
                self.assertGreater(s["saccades"],3)
                with store.pg.connect() as db:
                    self.assertEqual(db.execute("SELECT seed FROM studio.demonstrations").fetchall(),[(1,)])
                    self.assertEqual(db.execute("SELECT current_user").fetchone()[0],"eyetrack_app")
                    self.assertEqual(db.execute("SELECT count(*) FROM studio.saccades WHERE trial_id=%s",(self.letter,)).fetchone()[0],2)
                if _==1:
                    self.db.forget(self.pid)
                    self.assertEqual(store.sync()["saccades"],2)
                    self.assertEqual(store.status["trials"],1)
            finally:
                store.close()
