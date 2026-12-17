"""Camera-free sensor, library and deployment parity tests."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import alphabet, optics, scanpath, trajectory_engine as engine
import benchmark_hundred, benchmark_validate
from memory import Memory
from test_studio import passage

ROOT=Path(__file__).resolve().parent


class EyeResearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=optics.demo()

    def test_demo_has_reversible_shift(self):
        s=self.sample
        self.assertTrue(s["repeatable"])
        self.assertGreater(s["pupil_frames"],50)
        self.assertEqual(len(s["targets"]),7)
        self.assertEqual(len(s["trace"][0]),len(s["columns"]))
        self.assertEqual(len(optics.profile(s)),16)
        self.assertNotIn("mid",json.dumps(s))

    def test_refuse_unreliable_measurements(self):
        blank=np.ones((60,60),np.uint8)*80
        def reason():
            return optics.detect(blank,np.array([30.,30.]),19.,np.array([[4,4],[55,4],[55,55],[4,55]]),np.array([1.,0.]))["reason"]
        self.assertEqual(reason(),"no_spot")
        blank[28:31,24:27]=250
        blank[28:31,34:37]=250
        self.assertEqual(reason(),"multiple")
        blank[:]=240
        self.assertEqual(reason(),"exposure")
        s=optics.summarize([dict(status="missing",ms=i*33) for i in range(40)],{})
        self.assertFalse(s["available"])
        self.assertIsNone(optics.profile(s))
        self.assertIsNone(s["trace"][0][1])

    def test_library_separates_optics_and_face(self):
        with tempfile.TemporaryDirectory() as d:
            db=Memory(Path(d)/"local.db")
            a,b,*_=list(db.state()["passage"]["labels"])
            def ex(k,n,i):
                return k,passage(n,i),None,None,self.sample,False
            db.save("passage","train",[ex(k,n,i) for n,k in enumerate([a,b],1) for i in [7,8]])
            uid=db.save("passage","test",[ex(b,2,9)])[0]
            row=db.detail(uid)
            self.assertFalse(row["signal"]["face_enabled"])
            self.assertEqual(row["signal"]["optics"]["valid"],self.sample["valid"])
            self.assertNotIn("combined",row["result"])
            self.assertIn("optical",row["result"])
            self.assertEqual(len(row["result"]["relative"]),2)
            self.assertEqual(db.state()["passage"]["pairedOptics"],1)

    def test_new_letter_comparison(self):
        def sample(i):
            return alphabet.extract(alphabet.simulated(i))
        q=sample(232)
        bank=[(c,sample(i+26*j)) for j in range(2) for i,c in enumerate(alphabet.LETTERS)]
        v=alphabet.predict(q,bank)["evidence"]
        self.assertEqual(len(v["scores"]),26)
        self.assertEqual(len(v["without"]),7)
        self.assertEqual(alphabet.trajectory100(q).shape,(100,))
        q["path"]=q["path"][::9]
        self.assertIsNone(alphabet.trajectory100(q))

    def test_relative_position_invariance(self):
        events=scanpath.extract(passage(2,12))["events"]
        q=scanpath.relative_profile(events)
        self.assertIsNotNone(q)
        np.testing.assert_allclose(q,scanpath.relative_profile([dict(e,x=0,y=0) for e in events]))

    def test_import_contract_and_full_engine(self):
        head="angle_deg,amplitude_deg,speed_deg_s,hold_ms\n"
        for value in ("ms,x,y\n",head+"20,5,10,30\n",head+"0,nan,2,1\n"*260,head+"3,3,-1,1\n"*260):
            with self.assertRaises(ValueError):
                engine.parse_csv(value)
        rows=engine.parse_csv(head+"-1,2,90,150\n"*250)
        self.assertEqual(len(benchmark_hundred.features(rows)),100)
        v=engine.predict(ROOT/"angular.npz",rows)
        self.assertEqual(len(v["support"]),10)
        self.assertAlmostEqual(sum(x["contribution"] for x in v["support"]),v["margin"],places=4)
        d=json.loads((ROOT/"comparison.json").read_text())["validation"]
        self.assertAlmostEqual(d["full"]["cutoff"],v["cutoff"])
        self.assertEqual(v["accepted"],v["margin"]>=v["cutoff"])
        json.dumps(v,allow_nan=False)

    def test_joint_fit_matches_kernel_on_new_reader(self):
        rng=np.random.default_rng(19)
        def raw():
            return np.column_stack([rng.uniform(-180,180,250),rng.uniform(.1,12,250),
                         rng.uniform(10,200,250),rng.uniform(40,360,250)])
        readers=[[raw() for _ in range(4)] for _ in range(4)]
        data=[[engine.signatures(m) for m in reader] for reader in readers]
        folds=benchmark_validate.splits(np.arange(4),4,17)
        scores=benchmark_validate.scores(data,folds)
        i=folds[0][1][0]//4
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"trained.npz"
            benchmark_validate.export([r for j,r in enumerate(data) if j!=i],path,.1)
            v=engine.predict(path,readers[i][0])
            np.testing.assert_allclose(v["scores"],scores[4*i],atol=2e-6)

    def test_reader_disjoint_splits(self):
        folds=benchmark_validate.splits(np.arange(90),5,17)
        for train,test in folds:
            self.assertFalse(set(train//4)&set(test//4))
        self.assertEqual(sorted(np.concatenate([t for _,t in folds])),list(range(360)))
