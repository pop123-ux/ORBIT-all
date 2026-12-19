"""Offline unit tests for the scaled campaign's scientific and scheduling guards."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import orbit_scale_plan as plan


class ScalePlanTests(unittest.TestCase):
    def setUp(self):
        self.p = plan.validate_protocol(plan.read(ROOT / "configs/scale_protocol_v2.json"))
        self.best = {k: {"hparams":v[1]} for k,v in self.p["grids"].items()}
        self.finalists = {k:v[:2] for k,v in self.p["grids"].items()}

    def row(self,t,loss=3.0):
        m=self.p["models"][t["model"]]
        n=t["steps"]
        return {"task":t,"task_id":t["id"],"campaign_digest":"campaign",
                "source_sha":plan.SOURCE_SHA,"frozen_core_sha":plan.CORE_SHA,
                "source_bundle_digest":"bundle","protocol_digest":"protocol",
                "cohort_digest":"cohort","runtime":{"cohort_digest":"cohort"},
                "corpus":None if t["synthetic"] else {"hash":"corpus"},
                "status":"finished","completed_updates":n,"validation_loss":loss,
                "final_train_loss":loss,"divergence_reason":None,
                "evaluation_split":"synthetic" if t["synthetic"] else "val" if t["phase"] in ("discovery","tune","tune_verify") else "test",
                "optimizer_implementation":"orbit_qk" if t["optimizer"]=="orbit_paper_recipe" else t["optimizer"],
                "model_config":m,"parameter_count":plan.estimated_params(m),
                "nominal_tokens_processed":n*m["batch_size"]*m["grad_accum"]*m["block_size"],
                "loss_target_tokens":n*m["batch_size"]*m["grad_accum"]*(m["block_size"]-1),
                "train_index_sha256":"a"*64,"validation_index_sha256":"b"*64,
                "initial_parameter_sha256":"c"*64,"initial_validation_index_sha256":"d"*64}

    def campaign(self):
        return {"campaign_digest":"campaign","source_bundle_digest":"bundle",
                "protocol_digest":"protocol","cohort_digest":"cohort",
                "corpus":{"hash":"corpus"},"model_specs":self.p["models"]}

    def test_planned_counts_and_unique_ids(self):
        counts=[5,15,10,18,8,6,6,6]
        all_tasks=[]
        for phase,n in zip(plan.PHASES,counts):
            ts=plan.tasks_for(self.p,phase,self.finalists,self.best)
            self.assertEqual(len(ts),n)
            all_tasks.extend(ts)
        self.assertEqual(len(all_tasks),74)
        smoke=plan.smoke_tasks(self.p)
        self.assertEqual(len(smoke),15)
        all_tasks.extend(smoke)
        self.assertEqual(len({t["id"] for t in all_tasks}),89)
        self.assertTrue(all(t["synthetic"] for t in smoke))
        self.assertTrue(all(not t["synthetic"] for t in all_tasks[:-15]))

    def test_parameter_matching_and_token_budget(self):
        m=self.p["models"]
        self.assertEqual(plan.estimated_params(m["dense"]),1058761728)
        self.assertEqual(plan.estimated_params(m["gqa"]),1058761728)
        for spec in m.values():
            self.assertEqual(spec["batch_size"]*spec["block_size"]*spec["grad_accum"],8192)
        bad=copy.deepcopy(self.p)
        bad["models"]["ctx_2048"]["grad_accum"]=3
        with self.assertRaises(RuntimeError):
            plan.validate_protocol(bad)

    def test_disjoint_development_and_evaluation_seeds(self):
        bad=copy.deepcopy(self.p)
        bad["phases"]["confirm"]["seeds"][0]=bad["phases"]["tune"]["seed"]
        with self.assertRaises(RuntimeError):
            plan.validate_protocol(bad)

    def test_legacy_recipe_unchanged_and_not_retuned(self):
        fixed=self.p["legacy_recipe"]
        for phase in plan.PHASES:
            tasks=plan.tasks_for(self.p,phase,self.finalists,self.best)
            legacy=[t for t in tasks if t["optimizer"]==fixed["label"]]
            self.assertEqual(len(legacy),3 if phase=="confirm" else 0)
            for t in legacy:
                self.assertEqual(t["hparams"],fixed["hparams"])
        bad=copy.deepcopy(self.p)
        bad["legacy_recipe"]["hparams"]["matrix_lr"]*=2
        with self.assertRaises(RuntimeError):
            plan.validate_protocol(bad)

    def test_tuning_equal_grid_and_two_seed_selection(self):
        ts=plan.tasks_for(self.p,"tune")
        rows={t["id"]:self.row(t,loss=3+int(t["hparams"]==self.p["grids"][t["optimizer"]][2])) for t in ts}
        finals=plan.finalists(self.p,rows)
        vts=plan.tasks_for(self.p,"tune_verify",finals)
        verified={t["id"]:self.row(t,loss=2 if t["hparams"]==finals[t["optimizer"]][-1] else 4) for t in vts}
        result=plan.freeze(self.p,rows,verified)
        self.assertEqual(set(result),set(self.p["grids"]))
        for opt in result:
            self.assertEqual(result[opt]["hparams"],finals[opt][-1])
            self.assertEqual(result[opt]["finite_two_seed_candidates"],2)
        del verified[next(iter(verified))]
        with self.assertRaises(RuntimeError):
            plan.freeze(self.p,rows,verified)

    def test_all_divergent_candidates_block_confirmation(self):
        ts=plan.tasks_for(self.p,"tune")
        rows={t["id"]:self.row(t) for t in ts}
        for r in rows.values():
            if r["task"]["optimizer"]=="adamw":
                r.update(status="diverged",validation_loss=None)
        with self.assertRaises(RuntimeError):
            plan.finalists(self.p,rows)

    def test_terminal_row_guards_and_provenance(self):
        task=plan.tasks_for(self.p,"confirm",frozen=self.best)[0]
        row=self.row(task)
        c=self.campaign()
        plan.validate_row(row,task,c)
        for key,bad in [("source_sha","other"),("frozen_core_sha","other"),("corpus",{}),
                        ("protocol_digest","other"),("source_bundle_digest","other"),
                        ("cohort_digest","other"),("completed_updates",1),
                        ("parameter_count",1),("validation_loss",float("nan")),
                        ("optimizer_implementation","other"),("evaluation_split","val"),("nominal_tokens_processed",1),
                        ("initial_parameter_sha256","short")]:
            altered={**row,key:bad}
            with self.subTest(key=key),self.assertRaises(RuntimeError):
                plan.validate_row(altered,task,c)
        row.update(status="diverged",validation_loss=None,divergence_reason="nonfinite")
        plan.validate_row(row,task,c)

    def test_missing_and_unexpected_inventory_rows(self):
        task=plan.tasks_for(self.p,"discovery")[0]
        row=self.row(task)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(RuntimeError):
                plan.complete(root,[task],self.campaign())
            dest=root/"runs"/task["phase"]
            plan.write(dest/f"{task['id']}.json",row)
            self.assertEqual(len(plan.complete(root,[task],self.campaign())),1)
            plan.write(dest/"unexpected.json",row)
            with self.assertRaises(RuntimeError):
                plan.inventory(root,[task],self.campaign())

    def test_budget_guards(self):
        ledger={"finished":{"reserved_seconds":100,"charged_seconds":20},
                "in_flight":{"reserved_seconds":90}}
        self.assertEqual(plan.budget_used(ledger),110)
        self.assertEqual(plan.maximum_first_attempt_hours(self.p),43.0)
        self.assertEqual(plan.MAX_GPU_HOURS,50)
        self.assertEqual(plan.batch_size(250,100,8,90),2)
        self.assertEqual(plan.batch_size(800,100,8,90),8)
        self.assertEqual(plan.batch_size(99,100,8,90),0)
        self.assertEqual(plan.batch_size(800,100,8,3),3)

    def test_paired_statistics_and_stream_mismatch(self):
        tasks=plan.tasks_for(self.p,"confirm",frozen=self.best)
        rows=[self.row(t,3 if t["optimizer"]=="orbit_all" else 4)
              for t in tasks if t["optimizer"] in ("orbit_all","muon")]
        result=plan.paired_summary(rows,"orbit_all","muon","dense")
        self.assertEqual(result["mean_delta"],-1)
        self.assertEqual(result["finite_pairs"],3)
        altered=copy.deepcopy(rows)
        altered[0]["initial_parameter_sha256"]="x"*64
        with self.assertRaises(RuntimeError):
            plan.paired_summary(altered,"orbit_all","muon","dense")
        altered=copy.deepcopy(rows)
        altered[0]["train_index_sha256"]="x"*64
        with self.assertRaises(RuntimeError):
            plan.paired_summary(altered,"orbit_all","muon","dense")
        rows[0].update(status="diverged",validation_loss=None)
        result=plan.paired_summary(rows,"orbit_all","muon","dense")
        self.assertFalse(result["complete_coverage"])
        self.assertEqual(result["finite_pairs"],2)

    def test_modal_remote_paths_are_posix_on_windows(self):
        # Exercise the actual module-level image/mount definitions with Windows
        # path semantics, without requiring the Modal client or a cloud account.
        import importlib
        import pathlib
        import types
        from unittest.mock import patch

        importlib.import_module("orbit_scale_train")
        script = ROOT / "scripts" / "modal_scale_v2.py"
        source = compile(script.read_text(encoding="utf-8"), str(script), "exec")
        destinations, mounts = [], []

        class WindowsPath(pathlib.PureWindowsPath):
            def resolve(self):
                return self

            def is_file(self):
                return False

        class Image:
            @classmethod
            def debian_slim(cls, **kwargs):
                return cls()

            def apt_install(self, *args):
                return self

            def run_commands(self, *args):
                return self

            def pip_install(self, *args):
                return self

            def add_local_file(self, local, remote, **kwargs):
                self_test.assertTrue(pathlib.PureWindowsPath(local).is_absolute())
                self_test.assertTrue(remote.startswith("/") and "\\" not in remote)
                destinations.append(remote)
                return self

        class App:
            def __init__(self, *args):
                pass

            def function(self, **kwargs):
                mounts.extend(kwargs.get("volumes", {}))
                return lambda fn: fn

            def local_entrypoint(self):
                return lambda fn: fn

        self_test = self
        fake_modal = types.SimpleNamespace(
            Image=Image, App=App,
            Volume=types.SimpleNamespace(from_name=lambda *a, **k: object()),
            Dict=types.SimpleNamespace(from_name=lambda *a, **k: object()),
        )
        with patch.dict(sys.modules, {"modal": fake_modal}), \
             patch.object(sys, "path", list(sys.path)), \
             patch.object(pathlib, "Path", WindowsPath):
            namespace = {"__name__": "modal_windows_sim",
                         "__file__": r"E:\ORBIT-all\ORBIT-all-h100\scripts\modal_scale_v2.py"}
            exec(source, namespace)
        self.assertEqual(len(destinations), len(namespace["FILES"]))
        self.assertEqual(destinations, ["/opt/orbit-scale-v2/" + x for x in namespace["FILES"]])
        self.assertTrue(mounts)
        self.assertEqual(set(mounts), {"/scale"})

    def test_json_strict_and_digest_stable(self):
        self.assertEqual(plan.digest({"a":1,"b":2}),plan.digest({"b":2,"a":1}))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"row.json"
            plan.write(path,{"good":1})
            self.assertEqual(plan.read(path),{"good":1})
            with self.assertRaises(ValueError):
                plan.write(path,{"invalid":float("nan")})
            self.assertEqual(plan.read(path),{"good":1})


if __name__=="__main__":
    unittest.main()
