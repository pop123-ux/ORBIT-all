"""Render publication figures only from validated committed benchmark rows.

Usage: python scripts/render_manuscript.py --campaign /path/to/campaign --output /path/to/figures --version v2
No GPU, no checkpoint loading, no generated or imputed outcomes. V1 and V2 never mix.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

LABELS={"adamw":"AdamW","muon":"Muon","muont":"MuonT","orbit_qk":"ORBIT-QK","orbit_all":"ORBIT-all"}
COLORS={"adamw":"#777777","muon":"#0072B2","muont":"#009E73","orbit_qk":"#D55E00","orbit_all":"#AA3377"}
MARKERS={"adamw":"o","muon":"s","muont":"^","orbit_qk":"D","orbit_all":"P"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,
    "axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.color":"#D8DDE5","grid.linewidth":.5,"axes.axisbelow":True,
    "legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":300,
    "figure.constrained_layout.use":True})


def load_campaign(root,version):
    plan=importlib.import_module("qwen_manuscript_plan" if version=="v2" else "qwen_budget_plan")
    campaign=plan.read(root/"campaign.json")
    request=plan.read(root/"request.json")
    profile=campaign["profile"]
    plan.need(campaign["protocol_digest"]==plan.digest(request["protocol"]),"protocol digest mismatch")
    plan.need(request["protocol"]==plan.protocol(profile),"protocol version mismatch")
    val={k:v for k,v in campaign.items() if k not in ("digest","cohort_digest")}
    plan.need(plan.digest(val)==campaign["digest"],"campaign digest mismatch")
    plan.need(request["bundle"]["digest"]==campaign["bundle_digest"],"request bundle mismatch")
    frozen=plan.read(root/"frozen_recipes.json") if (root/"frozen_recipes.json").exists() else None
    if frozen is not None:
        plan.need(set(frozen)<=set(plan.METHODS),"unknown frozen method")
        plan.need(all(h in plan.GRIDS[m] for m,h in frozen.items()),"unregistered recipe")
    expected={}
    for phase in ("smoke","tune","confirm"):
        if phase=="confirm" and frozen is None: expected[phase]=[];continue
        if phase=="confirm" and version=="v2":
            expected[phase]=plan.tasks(profile,phase,frozen,eligible=frozen.keys())
        else: expected[phase]=plan.tasks(profile,phase,frozen)
    rows={};files={}
    for phase,ts in expected.items():
        byid={t["id"]:t for t in ts}
        for f in sorted((root/"runs"/phase).glob("*.json")):
            r=plan.read(f); tid=r["task_id"]
            plan.need(tid in byid and f.stem==tid and tid not in rows,"unregistered or duplicate result")
            plan.validate_row(r,byid[tid],campaign)
            if r["status"]=="finished":
                plan.need(math.isfinite(r["initial_loss"]) and r["initial_loss"]>0,"invalid initial loss")
                prev=0; last_time=0.
                for v in r["curve"]:
                    plan.need(prev<v["step"]<=r["updates"] and math.isfinite(v["seconds"]) and v["seconds"]>=last_time,"invalid curve order")
                    if v["eval_loss"] is not None: plan.need(math.isfinite(v["eval_loss"]) and v["eval_loss"]>0,"invalid evaluation point")
                    prev=v["step"];last_time=v["seconds"]
                plan.need(prev==r["updates"] and r["curve"][-1]["eval_loss"]==r["final_loss"],"missing final evaluation")
                plan.need(all(math.isfinite(r[k]) and r[k]>0 for k in ("training_seconds","peak_vram_gib")),"invalid resource metric")
                plan.need(0<=r["optimizer_seconds"]<=r["training_seconds"],"invalid optimizer time")
            rows[tid]=r;files[str(f.relative_to(root))]=plan.sha_file(f)
    for name in ("request.json","campaign.json","frozen_recipes.json","excluded_methods.json","final_summary.json","budget_ledger.json"):
        if (root/name).is_file():files[name]=plan.sha_file(root/name)
    # Pair only exact seed, initialization, sampled train indices and held-out eval indices;
    # reject mixed data rather than silently dropping a mismatch.
    plan.paired([r for r in rows.values() if r["task"]["phase"]=="confirm"])
    return plan,campaign,request,frozen,expected,rows,files


def csv_dump(path, data, fields):
    with open(path,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader();writer.writerows(data)


def render(root,output,version="v2"):
    root=Path(root);output=Path(output)
    plan,camp,request,frozen,expected,rows,files=load_campaign(root,version)
    excluded=plan.read(root/"excluded_methods.json") if (root/"excluded_methods.json").exists() else {}
    p=plan.PROFILES[camp["profile"]]
    methods=list(plan.METHODS)
    ordered=[m for m in LABELS if m in methods]
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="render-",dir=output.parent) as temp:
        dest=Path(temp); figures=[]
        def save(fig,name,caption):
            for ext in ("pdf","svg","png"):
                fig.savefig(dest/f"{name}.{ext}",bbox_inches="tight",facecolor="white",dpi=300)
            plt.close(fig)
            figures.append({"name":name,"caption":caption,"formats":["pdf","svg","png"]})
        # All intended cells, including unscheduled or missing cells and excluded methods.
        coverage=[]
        for phase in ("smoke","tune","confirm"):
            ts=expected[phase]
            if phase=="confirm" and frozen is None:
                ts=[plan.task(phase,m,plan.GRIDS[m][0],seed,p["confirm_steps"]) for m in methods for seed in p["seeds"]]
            elif phase=="confirm" and version=="v2":
                ts=ts+[plan.task(phase,m,plan.GRIDS[m][0],seed,p["confirm_steps"]) for m in methods if m not in (frozen or {}) for seed in p["seeds"]]
            for t in ts:
                r=rows.get(t["id"])
                state=r["status"] if r else "excluded" if t["method"] in excluded else "missing"
                coverage.append({"phase":phase,"method":t["method"],"seed":t["seed"],"recipe":t["hp"]["id"],
                                 "task_id":t["id"],"status":state})
        csv_dump(dest/"coverage.csv",coverage,["phase","method","seed","recipe","task_id","status"])
        states={"finished":"#009E73","diverged":"#D55E00","missing":"#D5DCE4","excluded":"#8E679C"}
        fig,ax=plt.subplots(figsize=(7.1,2.7))
        y=np.arange(len(ordered)); widths=.23
        for pi,phase in enumerate(("smoke","tune","confirm")):
            left=np.zeros(len(y))
            for state,color in states.items():
                vals=np.array([sum(c["method"]==m and c["phase"]==phase and c["status"]==state for c in coverage) for m in ordered])
                ax.barh(y+(pi-1)*widths,vals,left=left,height=widths*.9,color=color,label=state if pi==0 else None)
                left+=vals
            for i,n in enumerate(left):ax.text(n+.07,y[i]+(pi-1)*widths,phase[0].upper(),va="center",fontsize=7)
        ax.set_yticks(y,[LABELS[m] for m in ordered]);ax.invert_yaxis()
        ax.set_xlabel("Planned trial slots (S smoke · T tune · C confirmation)")
        ax.legend(ncols=4,loc="lower center",bbox_to_anchor=(.5,1.01))
        ax.set_xlim(0,max(2,max(sum(c["method"]==m and c["phase"]==phase for c in coverage) for m in ordered for phase in ("smoke","tune","confirm")))+.5)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        save(fig,"fig00_coverage","Trial accounting by method and phase. Missing/excluded cells are not loss observations; S/T/C identify phase. No scientific inference from smoke.")
        finished=[r for r in rows.values() if r["status"]=="finished"]
        conf=[r for r in finished if r["task"]["phase"]=="confirm"]
        tune=[r for r in rows.values() if r["task"]["phase"]=="tune"]
        # Raw tabular companion includes terminal statuses, raw loss and resources, not just plotted successes.
        fields=["task_id","phase","method","seed","recipe","status","updates","tokens","evaluation_split","initial_loss","final_loss","training_seconds","optimizer_seconds","peak_vram_gib","worker_seconds","divergence_reason","initial_weights_sha256","train_index_sha256","eval_index_sha256"]
        csv_dump(dest/"terminal_metrics.csv",[{**r,**{k:r["task"][k] for k in ("phase","method","seed")},"recipe":r["task"]["hp"]["id"]} for r in rows.values()],fields)
        points=[]
        if conf:
            fig,axs=plt.subplots(1,2,figsize=(7.1,2.75),sharey=True)
            for r in sorted(conf,key=lambda r:(ordered.index(r["task"]["method"]),r["task"]["seed"])):
                m=r["task"]["method"];seed=r["task"]["seed"]
                pts=[dict(step=0,seconds=0.,eval_loss=r["initial_loss"])]+[v for v in r["curve"] if v["eval_loss"] is not None]
                points.extend({"method":m,"seed":seed,"step":v["step"],"tokens":v["step"]*plan.TOKENS_PER_UPDATE,"elapsed_seconds":v["seconds"],"heldout_nll":v["eval_loss"]} for v in pts)
                style="-" if seed==p["seeds"][0] else "--" if seed==p["seeds"][1] else ":"
                for ax,x in zip(axs,([v["step"]*plan.TOKENS_PER_UPDATE/1000 for v in pts],[v["seconds"]/60 for v in pts])):
                    ax.plot(x,[v["eval_loss"] for v in pts],color=COLORS[m],ls=style,lw=1.5,marker=MARKERS[m],ms=3,alpha=.9)
            axs[0].set(xlabel="Input tokens (×1,000)",ylabel="Held-out NLL (nats/token)",title="(a) Token-matched")
            axs[1].set(xlabel="Elapsed loop time (min)",title="(b) Elapsed-time view")
            handles=[Line2D([0],[0],color=COLORS[m],marker=MARKERS[m],label=f"{LABELS[m]} (n={sum(r['task']['method']==m for r in conf)})") for m in ordered if any(r["task"]["method"]==m for r in conf)]
            fig.legend(handles=handles,ncols=3,loc="outside upper center",fontsize=8)
            save(fig,"fig01_loss_curves","Individual finished confirmation-seed curves; line style distinguishes paired seed. Initial NLL at step 0; elapsed time includes evaluation and progress commits and excludes model loading. Not a time-to-target or long-horizon claim.")
            pairs=plan.paired([r for r in rows.values() if r["task"]["phase"]=="confirm"])
            pairdata=[{"baseline":a["reference"],**b} for a in pairs for b in a["pairs"]]
            if pairdata:
                fig,ax=plt.subplots(figsize=(5.4,2.6))
                for i,a in enumerate(pairs):
                    ds=[b["delta"] for b in a["pairs"]]
                    if ds:
                        ax.plot([min(ds),max(ds)],[i,i],color="#343B46",lw=1.2)
                        ax.scatter(ds,[i]*len(ds),color=COLORS[a["reference"]],s=28,zorder=3)
                        ax.scatter([np.mean(ds)],[i],color="#111111",marker="|",s=160,zorder=4)
                    else:ax.text(.01,i,"No complete pairs",transform=ax.get_yaxis_transform(),va="center",fontsize=8)
                ax.set_yticks(range(len(pairs)),[f"{LABELS[a['reference']]} (n={len(a['pairs'])})" for a in pairs]);ax.invert_yaxis()
                ax.axvline(0,color="#111111",lw=.8,ls="--")
                ax.set_xlabel("Final NLL: ORBIT-all − baseline (nats/token)")
                save(fig,"fig02_paired_deltas","Negative values favor ORBIT-all. Dots are individually matched seeds, bar is observed min–max, black tick is mean; not a confidence interval. Unpaired seeds and resource failures are excluded.")
            csv_dump(dest/"paired_deltas.csv",[{"baseline_method":a["reference"],"seed":b["seed"],"orbit_all_loss":b["orbit_all"],"baseline_loss":b["baseline"],"delta":b["delta"]} for a in pairs for b in a["pairs"]],
                     ["baseline_method","seed","orbit_all_loss","baseline_loss","delta"])
            fig,axs=plt.subplots(1,2,figsize=(7.1,2.7))
            for m in ordered:
                rs=[r for r in conf if r["task"]["method"]==m]
                if not rs:continue
                for ax,key,xlabel in zip(axs,("training_seconds","peak_vram_gib"),("Update loop time (s)","Peak allocated VRAM (GiB)")):
                    ax.scatter([r[key] for r in rs],[r["final_loss"] for r in rs],label=LABELS[m],marker=MARKERS[m],color=COLORS[m],s=32)
                    ax.set_xlabel(xlabel)
            axs[0].set_ylabel("Final held-out NLL (nats/token)")
            axs[0].legend(fontsize=7)
            save(fig,"fig03_resource_tradeoffs","Each point is a finished confirmation seed. Update loop time excludes evaluation and model loading; peak allocated VRAM is PyTorch peak allocated, not provider-reserved memory. Equal nominal tokens; not total billed cost.")
            fig,ax=plt.subplots(figsize=(5.8,2.6))
            for i,m in enumerate(ordered):
                rs=[r for r in conf if r["task"]["method"]==m]
                if not rs:continue
                opt=[r["optimizer_seconds"]/r["updates"] for r in rs]
                rest=[(r["training_seconds"]-r["optimizer_seconds"])/r["updates"] for r in rs]
                ax.bar(i,np.mean(rest),color="#B8C6D9",width=.58,label="Other update" if i==0 else None)
                ax.bar(i,np.mean(opt),bottom=np.mean(rest),color=COLORS[m],width=.58,label="Optimizer" if i==0 else None)
                ax.scatter([i]*len(rs),[a+b for a,b in zip(opt,rest)],s=15,c="#111111",zorder=4)
            ax.set_xticks(range(len(ordered)),[LABELS[m] for m in ordered],rotation=20,ha="right");ax.set_ylabel("Seconds / update")
            ax.legend(handles=[Patch(color="#B8C6D9",label="Other update"),Patch(color="#444444",label="Optimizer (method color)")],fontsize=8)
            save(fig,"fig04_update_overhead","Mean measured update-time decomposition, dots show seed totals. Gram capture occurs in forward/backward timing, while root and parameter updates are in optimizer timing; the two segments are not total algorithm accounting.")
        csv_dump(dest/"heldout_curves.csv",points,["method","seed","step","tokens","elapsed_seconds","heldout_nll"])
        if tune:
            fig,ax=plt.subplots(figsize=(5.7,2.7))
            for i,m in enumerate(ordered):
                for j,h in enumerate(plan.GRIDS[m]):
                    rr=[r for r in tune if r["task"]["method"]==m and r["task"]["hp"]["id"]==h["id"] and r["status"]=="finished"]
                    if rr:ax.scatter(i+(j-.5)*.24,rr[0]["final_loss"],color=COLORS[m],marker="o" if j==0 else "s",s=35)
            ax.set_xticks(range(len(ordered)),[LABELS[m] for m in ordered],rotation=20,ha="right");ax.set_ylabel("Validation NLL (nats/token)")
            ax.legend(handles=[Line2D([],[],marker="o",color="#444",ls="",label="Low LR"),Line2D([],[],marker="s",color="#444",ls="",label="High LR")])
            save(fig,"fig05_lr_selection","Development split only. Low/high recipes are method-specific; missing/diverged trials have no numerical mark. Frozen recipes selected before confirmation.")
        spectrum_data=[]
        for r in conf:
            for stage,layers in r.get("activation_spectra",{}).items():
                plan.need(stage in ("initial","final"),"invalid spectrum stage")
                for layer,spec in layers.items():
                    vals=spec["eigenvalue_fractions"]
                    plan.need(len(vals)==spec["sample_rows"]==128 and abs(sum(vals)-1)<1e-6 and all(math.isfinite(v) and v>=0 for v in vals),"bad measured spectrum")
                    for k,v in enumerate(vals):
                        spectrum_data.append({"method":r["task"]["method"],"seed":r["task"]["seed"],"stage":stage,"layer":layer,
                                              "rank":k+1,"fraction":v,"trace":spec["trace"],"effective_rank":spec["effective_rank"]})
        csv_dump(dest/"activation_spectra.csv",spectrum_data,["method","seed","stage","layer","rank","fraction","trace","effective_rank"])
        if spectrum_data:
            fig,axs=plt.subplots(1,2,figsize=(7.1,2.7),sharey=True)
            for ax,stage in zip(axs,("initial","final")):
                for r in conf:
                    s=r.get("activation_spectra",{}).get(stage,{}).get("14")
                    if not s:continue
                    m=r["task"]["method"]
                    ax.plot(np.arange(1,129),np.maximum(s["eigenvalue_fractions"],1e-16),color=COLORS[m],alpha=.85,lw=1,
                            ls="-" if r["task"]["seed"]==p["seeds"][0] else "--")
                ax.set(xlabel="Sampled eigenvalue rank",yscale="log",title=stage.capitalize()+" checkpoint")
            axs[0].set_ylabel("Eigenvalue / total spectral mass")
            fig.legend(handles=[Line2D([],[],color=COLORS[m],label=LABELS[m]) for m in ordered if any(r["task"]["method"]==m for r in conf)],loc="outside upper center",ncols=3,fontsize=8)
            save(fig,"fig06_input_geometry","Measured 128-token uncentered input spectrum at middle Qwen layer (index 14), same held-out sample per paired seed. Zero eigenvalues are clipped to 1e-16 only for display. This is a sampled proxy, not the full Toner training statistic or causal evidence.")
        diagnostics=[{"method":r["task"]["method"],"seed":r["task"]["seed"],"metric":k,"value":v} for r in conf for k,v in r.get("diagnostics",{}).items() if v is not None]
        csv_dump(dest/"diagnostics.csv",diagnostics,["method","seed","metric","value"])
        manifest={"schema":2,"version":version,"campaign":camp,"profile":camp["profile"],"methods":methods,
                  "source_sha":request["protocol"]["source"],"core_sha":request["protocol"]["core"],"model":plan.MODEL,
                  "protocol":request["protocol"],"excluded_methods":excluded,"frozen_recipes":frozen,
                  "terminal_rows":len(rows),"finished_confirmation_rows":len(conf),"input_sha256":files,
                  "matplotlib":matplotlib.__version__,"numpy":np.__version__,"renderer_sha256":plan.sha_file(Path(__file__)),
                  "figures":figures,"qualification":"Descriptive short-horizon experiment; no imputed results or statistical confidence claims.",
                  "output_sha256":{f.name:plan.sha_file(f) for f in dest.iterdir() if f.is_file()}}
        plan.write(dest/"figure_manifest.json",manifest)
        (dest/"captions.md").write_text("# Figure notes (not manuscript prose)\n\n"+"\n\n".join(f"**{f['name']}.** {f['caption']}" for f in figures)+"\n",encoding="utf-8")
        output.mkdir(exist_ok=True)
        for f in dest.iterdir():shutil.copyfile(f,output/f.name)
        # Delete only stale renderer-owned figure/table files, never training data.
        for f in output.iterdir():
            if f.is_file() and (f.name.startswith("fig0") or f.name in ("paired_deltas.csv",)) and not (dest/f.name).exists(): f.unlink()
        return manifest


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--version",choices=("v1","v2"),required=True)
    args=ap.parse_args();print(json.dumps(render(args.campaign,args.output,args.version),indent=2))
