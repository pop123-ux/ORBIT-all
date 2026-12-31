"""Offline CPU integration test. Random tokens only. Never upload test results."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import fresh_study as f
import torch

if __name__=="__main__":
    f.preflight()
    for a in f.ARCH:
        model=f.build(a,True)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            x=torch.randint(128,(2,16))
            model(x,x).loss.backward()
    data={k:torch.randint(128,(500,)) for k in ['train','val','test']}
    rows=f.study(data,lambda r:None,float('inf'),'cpu',True)
    assert len(rows)==140 and all(r['status']=='finished' for r in rows)
    print("Validated",len(rows),"tiny trials")
