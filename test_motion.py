import os
import unittest
from pathlib import Path
import tempfile
import random
from unittest.mock import patch

import numpy as np
import app
import motion
import morphology
import zero
from infill import Context


def stream(offset=0,shift=0):
    rng=np.random.default_rng(1+offset)
    return [[i*32,shift+.035*((i//9)%5)+rng.normal(0,.0003),-.01*(i//45)] for i in range(135)]


class Readings(unittest.TestCase):
    def test_distance(self):
        self.assertEqual(motion.edits("kitten","sitting"),3)
        self.assertEqual(motion.edits(["new","book"],["book","here"]),2)
        self.assertEqual(motion.edits("a",""),1)
        self.assertEqual(motion.edits("","abc"),3)

    def test_invariant_and_no_landings(self):
        a=motion.measurements(stream())
        b=motion.measurements(stream(shift=.08))
        self.assertEqual(a["key"],b["key"])
        self.assertEqual(set(a["events"][0]),{"start","span","angle","amplitude","speed"})
        for seq in ([],[[t*30,.2,.2] for t in range(100)],[[t*30,None,None] for t in range(100)]):
            with self.assertRaises(ValueError):
                motion.measurements(seq)

    def test_attention_both_sides(self):
        c=Context(["a","b","c","d"],[list("abc")]*10+[list("dda")]*10)
        p,w=c.fill(np.array([[1.,0,0,0],[0.,0,0,0],[0,0,1.,0]]),masked=[1])
        self.assertGreater(w[1,1],0)
        self.assertGreater(w[1,2],0)
        self.assertGreater(p[1,1],p[1,3])
        np.testing.assert_allclose(p.sum(1),1.)
        np.testing.assert_allclose(w.sum(1),1.)

    def test_morphology(self):
        x=morphology.parse("the bird flies at dawn")
        self.assertEqual(x["parts"][2]["root"],"fly")
        self.assertEqual(x["parts"][2]["role"],"third")
        self.assertLess(x["penalty"],morphology.parse("the bird fly at dawn")["penalty"])
        self.assertLess(morphology.parse("birds fly")["penalty"],morphology.parse("birds flies")["penalty"])
        q=morphology.revise(np.array([[.9,.1,0.,0.],[0.,0.,.5,.5]]),["bird","birds","fly","flies"])
        self.assertGreater(q[1,3],q[1,2])

    def test_no_library_or_answer(self):
        with tempfile.TemporaryDirectory() as temp:
            s=app.Service(Path(temp))
            csv="ms,u,v,label,x,y\n"+"\n".join(",".join(map(str,p))+",hidden,200,50" for p in stream())
            with patch("scanpath.predict",side_effect=AssertionError),patch("sequence.hypotheses",side_effect=AssertionError):
                uid=s.handle("motion_csv",dict(csv=csv,mode="zero"))["id"]
                v=s.handle("motion",dict(id=uid))["item"]
                self.assertEqual(v["result"]["training"],0)
                self.assertIsNone(v["label"])
                self.assertEqual(v["result"]["text"],zero.predict(motion.stream_from(v["signal"]["events"]))["text"])
                s.handle("motion_label",dict(id=uid,text="an unseen sentence"))
                result=s.handle("motion",{})["item"]["result"]
                self.assertEqual(result["text"],v["result"]["text"])
                self.assertIn("score",result)
                self.assertNotIn("used",result)
                self.assertFalse(s.handle("state",{})["history"])
                self.assertEqual(s.archive.status["files"],1)
                s.handle("forget",dict(id=uid))
                self.assertFalse(s.handle("motion",{})["history"])

    def test_holdout_and_training(self):
        with tempfile.TemporaryDirectory() as root:
            svc=app.Service(Path(root))
            db=svc.store
            for n,t in enumerate(["dogs run","two cats play","read many books"]):
                db.motion_label(db.motion_save(motion.measurements(stream(n)),"train"),t)
            uid=db.motion_save(motion.measurements(stream(4)),"infer")
            with self.assertRaises(ValueError):
                db.motion_label(uid,"Dogs run!")
            db.motion_label(uid,"two dogs play")
            with self.assertRaises(ValueError):
                db.motion_label(uid,"replace this")
            self.assertEqual(db.motion_state()["training"],3)
            with self.assertRaises(ValueError):
                db.motion_save(motion.measurements(stream(4)),"train")

    @unittest.skipUnless(os.environ.get("EYETRACK_TEST_POSTGRES")=="1","Enable temporary PostgreSQL integration")
    def test_motion_pg(self):
        with tempfile.TemporaryDirectory() as root:
            svc=app.Service(Path(root),True)
            try:
                uid=svc.store.motion_save(motion.measurements(stream()),"zero")
                self.assertTrue(svc.archive.sync()["postgres"])
                with svc.archive.pg.connect() as db:
                    count=db.execute("SELECT count(*) FROM studio.saccades WHERE trial_id=%s AND amplitude_eye_widths IS NOT NULL AND amplitude_px IS NULL",(uid,)).fetchone()[0]
                    self.assertGreater(count,3)
                svc.handle("forget",dict(id=uid))
                self.assertEqual(svc.archive.status["saccades"],0)
            finally:
                svc.archive.close()
