"""One-time upload of the private, extracted recovery bundle. Never overwrite existing files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import modal
import modal_resume_guard as guard

VOLUME_NAME="orbit-all-revival-v1"
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True, help="directory containing corpus/, core/, production-v1/")
    parser.add_argument("--dry-run", action="store_true")
    args=parser.parse_args()
    base=args.bundle.resolve()
    guard.verify_corpus(base/"corpus"/"data")
    p=json.loads((ROOT/"configs/production_optimizer_protocol.json").read_text())
    c=json.loads((ROOT/"configs/protocol.json").read_text())
    tune,_=guard.audit(base/"production-v1",p,"tune")
    horizon,_=guard.audit_horizon(base/"core",c)
    guard.require(not tune["invalid"] and not horizon["invalid"], "invalid input rows; no upload")
    guard.require(tune["valid"]>0 and horizon["valid"]>0,"missing recovered evidence")
    paths=[]
    for rel in ("corpus/data","production-v1/runs/tune","core/runs/horizon","core/merged","core/analysis"):
        paths.extend(p for p in (base/rel).rglob("*") if p.is_file())
    print(json.dumps({"tune":tune,"horizon":horizon,"files":len(paths),
                      "bytes":sum(p.stat().st_size for p in paths)},indent=2))
    if args.dry_run:
        return
    volume=modal.Volume.from_name(VOLUME_NAME,create_if_missing=True)
    with volume.batch_upload(force=False) as upload:
        for path in sorted(paths):
            upload.put_file(str(path),"/"+path.relative_to(base).as_posix())
    print("Upload complete; run audit before requesting GPUs.")

if __name__=="__main__":
    main()
