"""CPU-only, read-only rendering for existing Qwen V1 or manuscript V2 volumes.

Returns a ZIP of verified figure files; does not write into the training volumes.
"""
from pathlib import Path, PurePosixPath
import io
import re
import sys
import tempfile
import zipfile
import modal

LOCAL=Path(__file__).resolve().parent
DEST=PurePosixPath("/opt/orbit-figures")
app=modal.App("orbit-all-manuscript-render")
image=(modal.Image.debian_slim(python_version="3.11")
       .pip_install("numpy==2.2.6","matplotlib==3.10.3"))
for filename in ("render_manuscript.py","qwen_manuscript_plan.py","qwen_budget_plan.py"):
    image=image.add_local_file(str(LOCAL/filename),(DEST/filename).as_posix(),copy=True)

VOLUMES={"v1":"orbit-all-qwen-budget-v1","v2":"orbit-all-qwen-manuscript-v2"}


@app.function(image=image,cpu=1,memory=3072,timeout=300,retries=0)
def make_figures(run_id,version):
    sys.path.insert(0,str(DEST))
    from render_manuscript import render
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}",run_id):raise ValueError("invalid run ID")
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)/"figures"
        render(Path("/evidence/campaigns")/run_id,dest,version)
        out=io.BytesIO()
        with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(dest.iterdir()):
                if f.is_file():z.write(f,f.name)
        return out.getvalue()


@app.local_entrypoint()
def main(version:str="v2",run_id:str="",output:str=""):
    if version not in VOLUMES:raise ValueError("use v1 or v2")
    run_id=run_id or ("qwen3-1b7-budget-v1" if version=="v1" else "qwen3-1b7-manuscript-v2")
    path=Path(output or f"{run_id}-figures.zip")
    if path.exists():raise FileExistsError(f"Will not overwrite {path}")
    volume=modal.Volume.from_name(VOLUMES[version],create_if_missing=False)
    data=make_figures.with_options(volumes={"/evidence":volume}).remote(run_id,version)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:f.write(data)
    print("Saved",path.resolve())
