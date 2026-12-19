import copy
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import qwen_budget_plan as p


class BudgetTests(unittest.TestCase):
    def test_budget_profiles_and_ceiling(self):
        self.assertEqual(p.select_profile(8),"full")
        self.assertEqual(p.first_attempt_seconds("full"),20640)
        self.assertAlmostEqual(float(p.dollars(20640)),20.64)
        self.assertLess(float(p.dollars(20640)+p.NON_WORKER_RESERVE)+8,40)
        self.assertEqual(p.select_profile(22),"compact")
        self.assertEqual(p.select_profile(28),"pilot")
        for prior in (30,40,41,-1,float("nan")):
            with self.assertRaises(RuntimeError):p.select_profile(prior)

    def test_scheduling_includes_reservations(self):
        self.assertEqual(p.batch_count(8,{},1200,12,2),2)
        ledger={"x":{"reserved_seconds":26500}}
        self.assertEqual(p.batch_count(8,ledger,1200,12,2),0)
        ledger["x"]["charged_seconds"]=100
        self.assertEqual(p.batch_count(8,ledger,1200,12,2),2)

    def test_matrix_no_seed_leakage(self):
        smoke=p.tasks("full","smoke");tune=p.tasks("full","tune")
        frozen={m:p.GRIDS[m][0] for m in p.METHODS}
        confirm=p.tasks("full","confirm",frozen)
        self.assertEqual([len(x) for x in (smoke,tune,confirm)],[4,8,12])
        self.assertEqual(len({t["id"] for t in smoke+tune+confirm}),24)
        self.assertFalse({t["seed"] for t in tune}&{t["seed"] for t in confirm})
        self.assertEqual(len(p.tasks("pilot","tune")),0)

    def test_freeze(self):
        ts=p.tasks("full","tune")
        rows={t["id"]:{"task":t,"status":"finished","final_loss":1 if t["hp"]["id"]=="hi" else 2} for t in ts}
        self.assertTrue(all(h["id"]=="hi" for h in p.freeze("full",rows).values()))
        rows.pop(next(iter(rows)))
        with self.assertRaises(RuntimeError):p.freeze("full",rows)

    def test_pairing_guards(self):
        frozen={m:p.GRIDS[m][0] for m in p.METHODS}
        rows=[{"task":t,"status":"finished","final_loss":2 if t["method"]=="orbit_all" else 3,
               "initial_weights_sha256":"a"*64,"train_index_sha256":"b"*64,"eval_index_sha256":"c"*64}
              for t in p.tasks("full","confirm",frozen)]
        self.assertEqual([v["mean_delta"] for v in p.paired(rows)],[-1,-1,-1])
        bad=copy.deepcopy(rows);bad[0]["train_index_sha256"]="z"*64
        with self.assertRaises(RuntimeError):p.paired(bad)

    def test_remote_destinations_stay_posix(self):
        import pathlib
        import types
        from unittest.mock import patch
        script=ROOT/"scripts/modal_qwen_budget.py"
        source=compile(script.read_text(encoding="utf-8"),str(script),"exec")
        destinations=[];mounts=[]
        class Win(pathlib.PureWindowsPath):
            def resolve(self):return self
            def is_file(self):return False
        class Image:
            @classmethod
            def debian_slim(cls,**kw):return cls()
            def apt_install(self,*a):return self
            def run_commands(self,*a):return self
            def pip_install(self,*a):return self
            def add_local_file(self,local,remote,**kw):
                destinations.append((local,remote));return self
        class App:
            def __init__(self,*a):pass
            def function(self,**kw):
                mounts.extend(kw.get("volumes",{}));return lambda fn:fn
            def local_entrypoint(self):return lambda fn:fn
        fake=types.SimpleNamespace(Image=Image,App=App,
             Volume=types.SimpleNamespace(from_name=lambda *a,**k:object()),
             Dict=types.SimpleNamespace(from_name=lambda *a,**k:object()))
        with patch.dict(sys.modules,{"modal":fake,"orbit_scale_train":types.SimpleNamespace()}), \
             patch.object(sys,"path",list(sys.path)),patch.object(pathlib,"Path",Win):
            ns={"__name__":"qwen_win_sim","__file__":r"E:\ORBIT-all\ORBIT-all-qwen\scripts\modal_qwen_budget.py"}
            exec(source,ns)
        self.assertEqual(len(destinations),len(ns["FILES"]))
        self.assertTrue(all(pathlib.PureWindowsPath(l).is_absolute() for l,_ in destinations))
        self.assertEqual([r for _,r in destinations],["/opt/orbit-qwen-budget/"+f for f in ns["FILES"]])
        self.assertEqual(set(mounts),{"/qwen"})

    def test_stop_state_and_migration_parser(self):
        from migrate_qwen_budget import app_rows, stopped
        r={"App ID":"ap-test","State":"stopped"}
        self.assertTrue(stopped(r))
        self.assertFalse(stopped({"App ID":"ap-test","State":"detached"}))
        self.assertEqual(app_rows({"apps":[r]}),[r])

    def test_all_methods_have_same_core_grids(self):
        self.assertEqual(p.GRIDS["muon"],p.GRIDS["orbit_all"])
        self.assertEqual(p.GRIDS["muon"],p.GRIDS["orbit_qk"])


if __name__=="__main__":unittest.main()
