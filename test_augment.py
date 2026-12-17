"""Compare augmented and original-only models without a physical camera."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import alphabet
import augment
import experiment
from memory import Memory


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples=[(k,alphabet.simulated(10+i),None) for i,k in enumerate(alphabet.LETTERS)]
        cls.bank=[(k,alphabet.extract(p)) for k,p,_ in cls.examples]
        cls.model=augment.Model(cls.bank)

    def test_reproducibility_and_provenance(self):
        source=self.bank[0][1]
        keys=[v["key"] for v in augment.views(source)]
        self.assertEqual(len(keys),augment.COPIES)
        self.assertEqual(keys,[v["key"] for v in augment.views(source)])
        self.assertEqual(len(self.model.keys),self.model.parents+self.model.generated)
        self.assertEqual(self.model.parents,26)
        self.assertTrue(set(keys).issubset(self.model.keys))
        self.assertFalse(set(keys)&{v["key"] for v in augment.views(source,3,True)})
        for sample in [source,next(augment.views(source))]:
            with self.assertRaisesRegex(ValueError,"overlaps"):
                self.model.predict(sample)
        with self.assertRaises(ValueError):
            augment.Model(self.bank[:-1])
        with self.assertRaises(ValueError):
            augment.Model(self.bank+[self.bank[1]])

    def test_one_real_per_class_and_separate_pilot(self):
        with tempfile.TemporaryDirectory() as d:
            store=Memory(Path(d)/"study.db")
            store.save("letter","train",self.examples)
            with self.assertRaises(ValueError):
                store.schedule("letter","test")
            with patch.object(self.model,"predict",wraps=self.model.predict) as call:
                ids=store.save("letter","test",[("Q",alphabet.simulated(201),None),("B",[],"missed")],pilot=self.model)
                self.assertEqual(len(call.call_args.args),1)
                self.assertNotIn("label",call.call_args.args[0])
                self.assertNotIn("face",call.call_args.args[0])
            reloaded=Memory(store.path)
            state=reloaded.state()
            self.assertEqual(state["letter"]["examples"],26)
            self.assertEqual(state["letter"]["total"],0)
            self.assertEqual(state["letter"]["ready"],0)
            self.assertEqual(state["pilot"]["attempts"],2)
            self.assertEqual(state["pilot"]["valid"],1)
            self.assertEqual(len(reloaded.detail(ids[0])["result"]["ranking"]),26)
            self.assertEqual(len(augment.plan(store,3)[1]),3)
            self.assertEqual({k for k,_ in augment.plan(store,26)[1]},set(alphabet.LETTERS)-{"Q"})
            reloaded.save("letter","train",[("Q",alphabet.simulated(220),None)])
            self.assertEqual(reloaded.state()["pilot"]["valid"],0)
            with self.assertRaisesRegex(ValueError,"changed"):
                reloaded.save("letter","test",[("X",alphabet.simulated(258),None)],pilot=self.model)

    def test_same_recording_both_predictions(self):
        s=alphabet.extract(alphabet.simulated(416))
        v=self.model.predict(s)
        self.assertEqual(set(q["id"] for q in v["ranking"]),set(alphabet.LETTERS))
        self.assertIn(v["baseline"],alphabet.LETTERS)
        self.assertEqual(v["examples"],26)
        self.assertIsNone(v["choice"])
        self.assertEqual(v,self.model.predict(s))

    def test_camera_worker_uses_only_real_trials(self):
        with tempfile.TemporaryDirectory() as d:
            store=Memory(Path(d)/"test.db")
            store.save("letter","train",self.examples)
            config=dict(db=str(store.path),task="pilot",mode="test",device=0,limit=6)
            def project(plan,rows,order):
                self.assertEqual(len(order),6)
                self.assertEqual(sum(s.get("message")=="Rest your eyes" for s in plan["segments"]),1)
                return [(k,alphabet.simulated(600+i),None) for i,(k,_) in enumerate(order)]
            with patch.object(experiment,"tracker"),patch.object(experiment,"capture",return_value=[]), \
                 patch.object(experiment,"project",side_effect=project),patch.object(experiment,"emit") as emit:
                experiment.run(config)
                self.assertTrue(emit.call_args.kwargs["pilot"])
            state=store.state()
            self.assertEqual(state["pilot"]["valid"],6)
            self.assertEqual(len(state["pilot"]["pending"]),20)
            self.assertEqual(state["letter"]["examples"],26)
