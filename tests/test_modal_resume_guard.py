"""No GPU, Modal authentication, or private evidence needed."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import modal_resume_guard as guard


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=json.loads((ROOT/"configs/production_optimizer_protocol.json").read_text())

    def row(self, task):
        return dict(task, schema=1, project=self.p["name"], core_base_sha=guard.CORE_SHA,
                    git_sha=guard.BENCH_SHA, protocol_digest=guard.PROTOCOL_DIGEST,
                    torch_version=guard.TORCH_VERSION, cuda_version=guard.CUDA_VERSION,
                    gpu_name=guard.GPU_NAME, device="cuda", batch_size=4, grad_accum=2,
                    tokens_per_update=4096, synthetic=False, parameter_count=123_551_232,
                    model_config={k:v for k,v in self.p["model"].items() if k not in ("batch_size","grad_accum")},
                    final_val_loss=5.0, final_train_loss_50=5.0, wall_seconds=400, peak_cuda_gib=4)

    def test_exact_task_matrix(self):
        tasks=guard.expected_tasks(self.p,"tune")
        self.assertEqual(len(tasks),55)
        rows={k:self.row(t) for k,t in tasks.items()}
        best=guard.select_best(rows,self.p)
        self.assertEqual(len(guard.expected_tasks(self.p,"confirm",best)),70)

    def test_historical_divergence_is_retained_not_selected(self):
        tasks=guard.expected_tasks(self.p,"tune")
        rows={k:self.row(t) for k,t in tasks.items()}
        first=next(k for k in sorted(rows) if rows[k]["optimizer"]=="lion")
        rows[first]["final_val_loss"]=math.nan
        rows[first]["final_train_loss_50"]=math.nan
        guard.validate_row(rows[first],tasks[first],self.p)
        self.assertTrue(guard.divergent(rows[first]))
        self.assertNotEqual(guard.select_best(rows,self.p)["lion"]["candidate_id"],rows[first]["candidate_id"])

    def test_mismatch_and_incomplete_fail_closed(self):
        task=next(iter(guard.expected_tasks(self.p,"tune").values()))
        row=self.row(task)
        row["git_sha"]="old"
        with self.assertRaises(RuntimeError): guard.validate_row(row,task,self.p)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"runs"/"tune"; root.mkdir(parents=True)
            (root/(task["task_id"]+".json")).write_text(json.dumps(row))
            status,_=guard.audit(Path(d),self.p,"tune")
            self.assertEqual(status["valid"],0)
            self.assertEqual(len(status["invalid"]),1)
            with self.assertRaises(RuntimeError): guard.complete(Path(d),self.p,"tune")
            with self.assertRaises(RuntimeError): guard.verify_corpus(root)

    def test_wrong_protocol_rejected(self):
        with self.assertRaises(RuntimeError): guard.verify_protocol(dict(self.p,name="changed"))


if __name__ == "__main__": unittest.main()
