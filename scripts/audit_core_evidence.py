"""Audit recovered merged evidence, preserving ambiguous duplicates and reporting sensitivity."""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import statistics
from pathlib import Path

from modal_resume_guard import CORE_SHA, CORE_PROTOCOL_DIGEST, require

EXPECTED = {"discovery":15,"matched_tune":30,"confirm":30,"family_ablation":48,
            "gqa_transfer":15,"qknorm_transfer":15,"rope_transfer":15,
            "moe_transfer":15,"context_transfer":18}

def audit_core(path):
    report = {}
    for phase, n in EXPECTED.items():
        rows = json.loads((path/"merged"/f"{phase}.json").read_text())
        groups = collections.defaultdict(list)
        for r in rows:
            require(r["git_sha"] == CORE_SHA and r["protocol_digest"] == CORE_PROTOCOL_DIGEST
                    and r["synthetic"] is False, f"incompatible {phase} row")
            require(math.isfinite(r["final_val_loss"]), f"nonfinite original {phase} row")
            groups[r["task_id"]].append(r)
        duplicates = {k:[{"source":r.get("_source"),"loss":r["final_val_loss"]} for r in v]
                      for k,v in groups.items() if len(v)>1}
        report[phase] = {"expected":n,"rows":len(rows),"unique":len(groups),
                         "count_matches":len(groups)==n,"duplicates":duplicates}
        if phase in ("confirm","gqa_transfer","moe_transfer") and len(groups)==n:
            # Show every possible selection for ambiguous duplicate task(s), not the best one.
            require(math.prod(len(g) for g in groups.values()) <= 16, "too many ambiguous duplicates")
            sensitivity=[]
            for sample in itertools.product(*groups.values()):
                actual = {(r["optimizer"],r["seed"]):r["final_val_loss"] for r in sample}
                seeds = sorted({r["seed"] for r in sample})
                pairs=[actual[("orbit_all",s)]-actual[("muon",s)] for s in seeds]
                sensitivity.append({"n_pairs":len(pairs),"mean_delta":statistics.mean(pairs),
                                    "wins":sum(d<0 for d in pairs),"paired_deltas":pairs})
            report[phase]["orbit_all_vs_muon_duplicate_sensitivity"] = sensitivity
    return report

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--core",required=True,type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=audit_core(args.core)
    rendered=json.dumps(report,indent=2,sort_keys=True)
    if args.out:
        args.out.write_text(rendered+"\n")
    print(rendered)
