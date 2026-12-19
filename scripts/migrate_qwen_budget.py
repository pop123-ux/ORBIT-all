"""Stop the known H100 app, archive its durable evidence, optionally launch Qwen."""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path
import qwen_budget_plan as plan

ROOT=Path(__file__).resolve().parents[1]
OLD_APP="ap-3B0pVY2u9zYV2tWi8FigqM"
OLD_VOLUME="orbit-all-h100-scale-v2"
OLD_PATH="/campaigns/h100-1b-v2"
OLD_NAME="orbit-all-h100-scale-v2"


def modal(*args,capture=True):
    return subprocess.run([sys.executable,"-m","modal",*args],text=True,
                          capture_output=capture,check=False)


def record(result,path):
    path.write_text((result.stdout or "")+"\nSTDERR:\n"+(result.stderr or "")+
                    f"\nEXIT={result.returncode}\n",encoding="utf-8")


def app_rows(value):
    if isinstance(value,list):return value
    if isinstance(value,dict):
        for v in value.values():
            if isinstance(v,list):return v
    return []


def stopped(row):
    norm={str(k).lower().replace(" ","_"):v for k,v in row.items()}
    state=str(norm.get("state",norm.get("status",""))).lower()
    return state in ("stopped","disabled","completed","terminated")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--already-spent-usd",type=float,required=True,help="Confirmed gross usage, including the old H100 run")
    parser.add_argument("--old-app-id",default=OLD_APP)
    parser.add_argument("--archive-dir",type=Path,default=ROOT.parent/"orbit-all-h100-archives")
    parser.add_argument("--old-app-stopped-confirmed",action="store_true",help="Use only after independently verifying old app has stopped if stop API fails")
    parser.add_argument("--workspace-budget-confirmed",action="store_true",help="Confirm actual gross workspace usage cap on Modal")
    parser.add_argument("--launch",action="store_true",help="After verified archive, start Qwen; otherwise only stop/archive")
    args=parser.parse_args()
    if args.launch:
        plan.need(args.workspace_budget_confirmed,"Set the Modal gross workspace usage budget first; no Qwen launch yet")
        profile=plan.select_profile(args.already_spent_usd)
    else:
        plan.available(args.already_spent_usd)
        profile=None
    plan.need(args.old_app_id.startswith("ap-"),"use exact old Modal application ID")
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest=(args.archive_dir/stamp).resolve();dest.mkdir(parents=True,exist_ok=False)
    print("Stopping old app:",args.old_app_id,flush=True)
    stop=modal("app","stop","--yes",args.old_app_id)
    record(stop,dest/"stop.txt")
    apps=modal("app","list","--json")
    record(apps,dest/"app_list.txt")
    rows=[]
    if apps.returncode==0:
        try:rows=app_rows(json.loads(apps.stdout))
        except (ValueError,TypeError):pass
    old=[r for r in rows if args.old_app_id in json.dumps(r)]
    is_stopped=stop.returncode==0 or bool(old and all(stopped(r) for r in old)) or args.old_app_stopped_confirmed
    plan.need(is_stopped,"Stop could not be verified; inspect the dashboard. No archive/launch until the old app is stopped.")
    other=[r for r in rows if OLD_NAME in json.dumps(r) and args.old_app_id not in json.dumps(r) and not stopped(r)]
    if other:
        print("Other potentially active old-campaign apps:",json.dumps(other,indent=2),flush=True)
        plan.need(not args.launch,"Stop/verify other old-campaign apps before launch.")
    record(modal("app","info",args.old_app_id),dest/"old_app_info.txt")
    record(modal("app","logs",args.old_app_id),dest/"old_app_recent_logs.txt")
    record(modal("billing","report","--for","today","--show-resources","--json"),dest/"billing_report.txt")
    target=dest/"campaign"
    print("Downloading all committed files from the old volume; remote volume is untouched.",flush=True)
    downloaded=modal("volume","get",OLD_VOLUME,OLD_PATH,str(target),capture=False)
    plan.need(downloaded.returncode==0 and target.is_dir(),"full volume download failed; no launch")
    files={str(f.relative_to(dest)):{"bytes":f.stat().st_size,"sha256":plan.sha_file(f)}
           for f in sorted(target.rglob("*")) if f.is_file()}
    plan.need(files,"no committed evidence downloaded; inspect volume before launching")
    # When corpus preparation completed, verify bytes against the original
    # manifest as well as recording new per-file archive hashes.
    verified_corpora=[]
    for manifest_path in target.rglob("manifest.json"):
        if manifest_path.parent.name!="data":continue
        original=plan.read(manifest_path)
        if not isinstance(original.get("sha256"),dict):continue
        for filename,checksum in original["sha256"].items():
            f=manifest_path.parent/filename
            plan.need(f.is_file() and plan.sha_file(f)==checksum,f"old corpus checksum mismatch: {f}")
        verified_corpora.append(str(manifest_path.relative_to(dest)))
    counts={phase:sum(1 for f in target.rglob("*.json") if f.parent.name==phase and f.parent.parent.name=="runs")
            for phase in ("smoke","discovery","tune","tune_verify","confirm","family_ablation",
                          "architecture_transfer","context_transfer","horizon")}
    artifact={"old_app_id":args.old_app_id,"old_volume":OLD_VOLUME,"old_remote_path":OLD_PATH,
              "archive_path":str(dest),"old_app_stopped":True,"old_volume_preserved":True,
              "archive_verified":True,"already_spent_usd":args.already_spent_usd,
              "file_count":len(files),"files":files,"created_utc":stamp,
              "old_terminal_counts":counts,"verified_corpus_manifests":verified_corpora,
              "qualification":"All files retrieved from persistent volume; in-memory weights and uncommitted final interval cannot be recovered."}
    manifest=dest/"archive_manifest.json";plan.write(manifest,artifact)
    print(json.dumps({"archive":str(dest),"file_count":len(files),"manifest":str(manifest),
                      "already_spent_usd":args.already_spent_usd,"selected_profile":profile,
                      "old_terminal_counts":counts,"verified_corpus_manifests":verified_corpora},indent=2),flush=True)
    if not args.launch:return
    plan.need(not other,"potential concurrent old app")
    subprocess.run([sys.executable,"-m","modal","run","--detach",str(ROOT/"scripts/modal_qwen_budget.py"),
                    "--already-spent-usd",str(args.already_spent_usd),"--archive-manifest",str(manifest),
                    "--workspace-budget-confirmed"],check=True,cwd=ROOT)


if __name__=="__main__":main()
