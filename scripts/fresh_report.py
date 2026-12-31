"""Descriptive plots from a single campaign only."""
import csv, json, sys, hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(root):
    raw=(root/"rows.json").read_bytes()
    rows=json.loads(raw)
    out=root/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        for ext in ("svg","pdf","png"):
            fig.savefig(out/(name+"."+ext),dpi=300,bbox_inches="tight")
        plt.close(fig)
    def table(name,items,fields):
        with (out/name).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields.split(),extrasaction="ignore")
            w.writeheader()
            w.writerows(items)
    table("trials.csv",rows,"phase arch method seed scale steps status reason tokens nll wall_s update_s optimizer_s peak_gib params")
    done=[r for r in rows if r["status"]=="finished"]
    screen=[r for r in done if r["phase"]=="screen"]
    if screen:
        fig,axes=plt.subplots(1,2,figsize=(7,4),layout="constrained",sharey=True)
        for ax,k,label in zip(axes,("nll","update_s"),("Validation NLL","Training updates (s)")):
            ax.scatter([r[k] for r in screen],range(len(screen)),color="#006D77")
            ax.set_xlabel(label)
        axes[0].set_yticks(range(len(screen)),[r["method"] for r in screen])
        save(fig,"screen")
    test={(r["arch"],r["seed"],r["method"]):r for r in done if r["phase"] in ("confirm","architecture")}
    pairs=[]
    for (a,s,m),r in test.items():
        b=test.get((a,s,"muon"))
        if not b or m=="muon":continue
        if any(b[k]!=r[k] for k in ("init","train_hash","eval_hash","tokens","split")):
            raise ValueError("unmatched test pair")
        pairs.append(dict(arch=a,seed=s,method=m,delta=r["nll"]-b["nll"],ratio=r["wall_s"]/b["wall_s"]))
    dense={(p["seed"],p["method"]):p["delta"] for p in pairs if p["arch"]=="dense"}
    for p in pairs:
        d=dense.get((p["seed"],p["method"]))
        if d is not None:p["interaction"]=p["delta"]-d
    table("paired.csv",pairs,"arch method seed delta ratio interaction")
    if pairs:
        fig,axes=plt.subplots(1,3,figsize=(9,5.5),sharey=True,layout="constrained")
        labels=sorted(set((p["arch"],p["method"]) for p in pairs))
        for ax,k,title,ref in zip(axes,("delta","ratio","interaction"),("Test NLL − Muon","Wall time / Muon","ΔNLL vs dense Δ"),(0,1,0)):
            ax.axvline(ref,color=".45",ls="--",lw=.8)
            for p in pairs:
                if k not in p or (k=="interaction" and p["arch"]=="dense"):continue
                i=labels.index((p["arch"],p["method"]))
                ax.scatter(p[k],i+.15*(p["seed"]-202),s=16,color=["#0072B2","#D55E00","#009E73"][p["seed"]-201])
            ax.set_title(title,fontsize=9)
        axes[0].set_yticks(range(len(labels)),[" / ".join(l) for l in labels])
        save(fig,"paired")
    rs=[r for r in test.values() if r["arch"]=="dense"]
    if rs:
        fig,axes=plt.subplots(1,2,figsize=(7,3),sharey=True,layout="constrained")
        for ax,k,title in zip(axes,("step","seconds"),("Updates","Elapsed seconds")):
            for i,m in enumerate(sorted(set(r["method"] for r in rs))):
                for j,r in enumerate(q for q in rs if q["method"]==m):
                    ax.plot([v[k] for v in r["curve"]],[v["nll"] for v in r["curve"]],
                            color=f"C{i}",alpha=.75,ls=["-","--",":"][r["seed"]-201],label=m if j==0 else None)
            ax.set_xlabel(title)
        axes[0].set_ylabel("Dense test NLL")
        axes[1].legend(fontsize=7)
        save(fig,"dense")
    (out/"coverage.json").write_text(json.dumps(dict(expected=140,recorded=len(rows),finished=len(done),
        rows_sha256=hashlib.sha256(raw).hexdigest(),notes="Only completed pairs shown. Blue/orange/green = seeds 201/202/203 in paired. Negative loss difference favors variant. Screen uses validation only. See trials.csv for failures."),indent=2))


if __name__=="__main__":report(Path(sys.argv[1]))
