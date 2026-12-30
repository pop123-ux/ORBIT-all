"""Synthetic fixtures are ONLY tests and never exported as experiment evidence."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import qwen_manuscript_plan as p
import qwen_budget_plan as old
from render_manuscript import render


def fixture(root,plan,version,full=True,broken=False):
    profile="compact"
    vals={"profile":profile,"protocol_digest":plan.digest(plan.protocol(profile)),
          "bundle_digest":"bundle","assets_digest":"assets","run_id":"test-fixture"}
    c={**vals,"digest":plan.digest(vals),"cohort_digest":"cohort"}
    plan.write(root/"campaign.json",c)
    plan.write(root/"request.json",{"profile":profile,"protocol":plan.protocol(profile),"bundle":{"digest":"bundle"}})
    frozen={m:plan.GRIDS[m][0] for m in plan.METHODS}
    plan.write(root/"frozen_recipes.json",frozen)
    ts=plan.tasks(profile,"confirm",frozen)+plan.tasks(profile,"tune")
    for t in ts:
        if not full and t["method"]=="muont":continue
        loss=2.1 if t["method"]=="orbit_all" else 2.2
        r={"task_id":t["id"],"task":t,"campaign_digest":c["digest"],"source_sha":plan.SOURCE_SHA,
           "core_sha":plan.CORE_SHA,"bundle_digest":"bundle","assets_digest":"assets","runtime":{"cohort_digest":"cohort"},
           "parameters":plan.PARAMETERS,"status":"finished","updates":t["steps"],"tokens":t["steps"]*plan.TOKENS_PER_UPDATE,
           "evaluation_split":"test" if t["phase"]=="confirm" else "val","initial_loss":2.5,"final_loss":loss,
           "curve":[{"step":t["steps"],"seconds":18,"eval_loss":loss}],"initial_weights_sha256":"a"*64,
           "train_index_sha256":("z" if broken and t["method"]=="muon" else "b")*64,"eval_index_sha256":"c"*64,
           "training_seconds":16,"optimizer_seconds":3,"worker_seconds":20,"peak_vram_gib":23,"diagnostics":{}}
        plan.write(root/"runs"/t["phase"]/f"{t['id']}.json",r)


class RenderTests(unittest.TestCase):
    def test_v2_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"run";out=Path(d)/"figures"
            fixture(root,p,"v2",full=False)
            m=render(root,out,"v2")
            self.assertEqual(m["finished_confirmation_rows"],8)
            self.assertEqual(len(m["figures"]),6)
            self.assertTrue((out/"fig01_loss_curves.pdf").read_bytes().startswith(b"%PDF"))
            self.assertIn("missing",(out/"coverage.csv").read_text())
            self.assertNotIn("muont,",(out/"paired_deltas.csv").read_text())
            self.assertEqual(len(list(out.glob("*.svg"))),6)
            self.assertEqual(len(list(out.glob("*.png"))),6)

    def test_v1(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"run";out=Path(d)/"figures"
            fixture(root,old,"v1")
            m=render(root,out,"v1")
            self.assertEqual(m["finished_confirmation_rows"],8)

    def test_bad_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"run";out=Path(d)/"figures"
            fixture(root,p,"v2",broken=True)
            with self.assertRaises(RuntimeError):render(root,out,"v2")
            self.assertFalse(out.exists())

    def test_no_rows_only_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"run";out=Path(d)/"figures"
            fixture(root,p,"v2");import shutil;shutil.rmtree(root/"runs")
            m=render(root,out,"v2")
            self.assertEqual(m["finished_confirmation_rows"],0)
            self.assertEqual([f["name"] for f in m["figures"]],["fig00_coverage"])


if __name__=="__main__":unittest.main()
