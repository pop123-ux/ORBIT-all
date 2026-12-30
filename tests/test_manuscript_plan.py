import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import qwen_manuscript_plan as p


class ManuscriptPlan(unittest.TestCase):
    def test_budget_profiles(self):
        self.assertEqual(p.select_profile(8),"full")
        self.assertEqual(p.first_attempt_seconds("full"),20100)
        self.assertAlmostEqual(float(p.dollars(20100)+p.NON_WORKER_RESERVE)+8,33.10)
        self.assertEqual(p.select_profile(20),"compact")
        self.assertEqual(p.select_profile(26),"pilot")
        for prior in (27,40,41,-1,float("nan")):
            with self.assertRaises(RuntimeError):p.select_profile(prior)

    def test_all_methods_and_paired_seeds(self):
        smoke=p.tasks("full","smoke");tune=p.tasks("full","tune")
        confirm=p.tasks("full","confirm",{m:p.GRIDS[m][0] for m in p.METHODS})
        self.assertEqual([len(x) for x in (smoke,tune,confirm)],[5,10,10])
        self.assertEqual(len({t["id"] for t in smoke+tune+confirm}),25)
        self.assertEqual({t["steps"] for t in confirm},{60})
        self.assertEqual({t["steps"] for t in tune},{20})
        self.assertFalse({t["seed"] for t in tune}&{t["seed"] for t in confirm})
        self.assertEqual(p.TONER_CONFIG["inner_strength"],.5)
        self.assertEqual(p.TONER_CONFIG["outer_strength"],.125)

    def test_exclusion_only_explicit(self):
        eligible=[m for m in p.METHODS if m!="muont"]
        tasks=p.tasks("full","tune",eligible=eligible)
        rows={t["id"]:{"task":t,"status":"finished","final_loss":1.0} for t in tasks}
        frozen=p.freeze("full",rows,eligible=eligible)
        self.assertNotIn("muont",frozen)
        self.assertEqual(len(p.tasks("full","confirm",frozen,eligible=eligible)),8)
        with self.assertRaises(RuntimeError):p.freeze("full",rows)
        with self.assertRaises(RuntimeError):p.tasks("full","confirm",frozen)

    def test_no_cross_split_or_seed_pairing(self):
        frozen={m:p.GRIDS[m][0] for m in p.METHODS}
        rs=[{"task":t,"status":"finished","final_loss":2 if t["method"]=="orbit_all" else 3,
             "initial_weights_sha256":"a"*64,"train_index_sha256":"b"*64,"eval_index_sha256":"c"*64}
            for t in p.tasks("full","confirm",frozen)]
        self.assertEqual([d["mean_delta"] for d in p.paired(rs)],[-1]*4)
        rs[0]["train_index_sha256"]="z"*64
        with self.assertRaises(RuntimeError):p.paired(rs)

    def test_full_timeout_reservations(self):
        self.assertEqual(p.batch_count(8,{"a":{"reserved_seconds":26500}},1200,12,2),0)
        self.assertEqual(p.batch_count(8,{},1200,12,2),2)

    def test_windows_remote_paths(self):
        import pathlib
        import types
        from unittest.mock import patch
        script=Path(__file__).resolve().parents[1]/"scripts/modal_qwen_manuscript.py"
        source=compile(script.read_text(encoding="utf-8"),str(script),"exec")
        destinations=[]
        class Win(pathlib.PureWindowsPath):
            def resolve(self):return self
            def is_file(self):return False
        class Image:
            @classmethod
            def debian_slim(cls,**kw):return cls()
            def apt_install(self,*a):return self
            def run_commands(self,*a):return self
            def pip_install(self,*a):return self
            def add_local_file(self,local,remote,**kw):destinations.append((local,remote));return self
        class App:
            def __init__(self,*a):pass
            def function(self,**kw):return lambda fn:fn
            def local_entrypoint(self):return lambda fn:fn
        fake=types.SimpleNamespace(Image=Image,App=App,
             Volume=types.SimpleNamespace(from_name=lambda *a,**k:object()),
             Dict=types.SimpleNamespace(from_name=lambda *a,**k:object()))
        with patch.dict(sys.modules,{"modal":fake,"orbit_scale_train":types.SimpleNamespace()}),patch.object(sys,"path",list(sys.path)),patch.object(pathlib,"Path",Win):
            ns={"__name__":"qwen_win_sim","__file__":r"E:\ORBIT-all\scripts\modal_qwen_manuscript.py"}
            exec(source,ns)
        self.assertEqual([r for _,r in destinations],["/opt/orbit-qwen-manuscript/"+f for f in ns["FILES"]])


if __name__=="__main__":unittest.main()
