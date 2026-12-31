"""Fresh experiments. No checkpoint reads. Fixed recipe comparison followed by independent tuning."""
import hashlib, time, math, random, json, gc
from types import SimpleNamespace
import torch
from torch import nn
from orbit_all import ResearchLM, ModelConfig, OrbitAll
from orbit_all.v2 import VARIANTS, OrbitV2

ARCH = dict(dense={},gqa={"n_kv_head":2},norm={"qk_norm":True},hybrid={},
            heads4={"n_head":4,"n_kv_head":4},moe={"moe_experts":4})
BASE=("muon","orbit_qk_fast","orbit_all","orbit_v2")
SCREEN=("muon","orbit_all",*VARIANTS,"adamw","muont","orbit_all_minus_qk",
        "orbit_all_minus_swiglu","orbit_all_minus_embedding","orbit_all_minus_vo")
FINAL=("muon","orbit_qk_fast","orbit_all","orbit_v2","adamw","muont")


class Mixed(ResearchLM):
    def __init__(self,cfg):
        super().__init__(cfg)
        d=cfg.n_embd
        for b in self.blocks[1::2]:
            b.attn=Mixer(d)

    def functional_roles(self):
        roles=super().functional_roles()
        for key in ("qk","vo"):
            roles[key]=[r for r in roles[key] if r["layer"]%2==0]
        return roles


class Mixer(nn.Module):
    log_inv_freq=None
    def __init__(self,d):
        super().__init__()
        self.in_proj=nn.Linear(d,d*2,bias=False)
        self.out_proj=nn.Linear(d,d,bias=False)
        self.kernel=nn.Parameter(torch.ones(d,5)/5)

    @property
    def q_proj(self):return self.in_proj
    k_proj=v_proj=o_proj=q_proj  # placeholders removed by Mixed.functional_roles

    def forward(self,x):
        a,b=self.in_proj(x).chunk(2,-1)
        y=nn.functional.conv1d(nn.functional.pad(a.transpose(1,2),(4,0)),
                               self.kernel[:,None],groups=a.shape[-1])
        return self.out_proj(y.transpose(1,2)*b.sigmoid())


def build(arch,tiny=False):
    cfg=dict(n_embd=32 if tiny else 384,n_layer=2 if tiny else 6,
             n_head=8,n_kv_head=8,mlp_hidden=64 if tiny else 1024,
             vocab_size=128 if tiny else 50257,block_size=16 if tiny else 256)
    cfg.update(ARCH[arch])
    return (Mixed if arch=="hybrid" else ResearchLM)(ModelConfig(**cfg))


def optimizer(model,m,scale):
    hp=dict(matrix_lr=.008*scale,aux_lr=.0036*scale,weight_decay=.006)
    if m=="adamw":
        return torch.optim.AdamW(model.parameters(),lr=.0006*scale,betas=(.9,.95),weight_decay=.1)
    if m=="muont":
        from qwen_muont import QwenMuonT
        layers=[SimpleNamespace(self_attn=b.attn,mlp=b.ffn) for b in model.blocks]
        proxy=SimpleNamespace(native=SimpleNamespace(model=SimpleNamespace(layers=layers),
                              get_input_embeddings=lambda:model.token_embedding),
                              parameters=model.parameters,set_stat_collection=model.set_stat_collection)
        return QwenMuonT(proxy,hp,cpu_test=not model.token_embedding.weight.is_cuda)
    if m in VARIANTS:return OrbitV2(model,m,**hp)
    return OrbitAll(model,mode=m,**hp)


def preflight():
    torch.set_num_threads(2)
    for arch in ARCH:
        for m in (SCREEN if arch=="dense" else BASE):
            torch.manual_seed(77)
            model=build(arch,True)
            opt=optimizer(model,m,1)
            for _ in range(2):
                opt.zero_grad()
                if hasattr(opt,"prepare"):opt.prepare()
                x=torch.randint(128,(2,16))
                if m=="muont":opt.begin_microbatch()
                loss=model(x,x).loss
                if m=="muont":opt.end_microbatch()
                loss.backward()
                if m=="muont":opt.step(1)
                else:opt.step()
            if m=="muont":opt.close()
            assert all(torch.isfinite(p).all() for p in model.parameters()),(arch,m)
            if m=="orbit_all":ref=[p.detach().clone() for p in model.parameters()]
            if m=="orbit_all_fast":
                for a,b in zip(ref,model.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
            if m=="orbit_v2":
                assert opt.diagnostics()["qk_relative_change"]<=.25001
    print("CPU optimizer checks passed",flush=True)


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def train(data,phase,arch,m,seed,steps,scale,deadline,device="cuda",tiny=False):
    torch.manual_seed(seed)
    model=build(arch,tiny)
    init=digest(torch.cat([p.detach().flatten() for p in model.parameters()]))
    model.to(device)
    opt=optimizer(model,m,scale)
    rates=[g["lr"] for g in opt.param_groups]
    split="test" if phase in ("confirm","architecture") else "val"
    seq=model.config.block_size
    def batches(arr,n,s):
        start=torch.randint(len(arr)-seq,(n,2,1),generator=torch.Generator().manual_seed(s))
        return arr[start+torch.arange(seq)].long()
    tr=batches(data["train"],steps,seed+31000)
    ev=batches(data[split],4,seed+45000)
    gpu=device=="cuda"
    def sync():
        if gpu:torch.cuda.synchronize()
    if gpu:torch.cuda.reset_peak_memory_stats()
    def loss(x):
        x=x.to(device)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=gpu):
            return model(x,x).loss
    curve=[]
    start=time.monotonic()
    elapsed=opt_s=0.
    @torch.no_grad()
    def evaluate(i):
        model.eval()
        val=float(torch.stack([loss(x) for x in ev]).mean())
        if not math.isfinite(val):raise FloatingPointError("validation")
        curve.append(dict(step=i,nll=val,seconds=time.monotonic()-start,update_s=elapsed))
        model.train()
    try:
        evaluate(0)
        for i,x in enumerate(tr):
            if time.monotonic()>deadline:raise TimeoutError("campaign deadline")
            t=time.monotonic()
            for g,r in zip(opt.param_groups,rates):
                g["lr"]=r*min(1,(i+1)/min(8,steps))*(.55+.45*math.cos(math.pi*i/steps))
            opt.zero_grad(set_to_none=True)
            if hasattr(opt,"prepare"):opt.prepare()
            if m=="muont":opt.begin_microbatch()
            l=loss(x)
            if m=="muont":opt.end_microbatch()
            if not torch.isfinite(l):raise FloatingPointError("training")
            l.backward()
            sync()
            u=time.monotonic()
            if m=="muont":opt.step(1)
            else:opt.step()
            sync()
            opt_s+=time.monotonic()-u
            elapsed+=time.monotonic()-t
            if (i+1)%max(1,steps//4)==0 or i+1==steps:evaluate(i+1)
        return dict(status="finished",init=init,train_hash=digest(tr),eval_hash=digest(ev),
                    split=split,curve=curve,nll=curve[-1]["nll"],update_s=elapsed,
                    wall_s=time.monotonic()-start,optimizer_s=opt_s,tokens=tr.numel(),
                    peak_gib=torch.cuda.max_memory_allocated()/2**30 if gpu else 0,
                    params=sum(p.numel() for p in model.parameters()),
                    diagnostics=getattr(opt,"diagnostics",lambda:{})())
    finally:
        if m=="muont":opt.close()


def study(data,save,deadline,device="cuda",tiny=False):
    rng=random.Random(310)
    rows=[]
    def group(phase,arch,methods,seed,steps,scales):
        tasks=[(m,s) for m in methods for s in scales[m]]
        rng.shuffle(tasks)
        pair=None
        for m,s in tasks:
            gc.collect()
            if time.monotonic()>deadline:raise TimeoutError("budget stop")
            row=dict(phase=phase,arch=arch,method=m,seed=seed,scale=s,steps=2 if tiny else steps)
            print(row,flush=True)
            try:
                row.update(train(data,phase,arch,m,seed,2 if tiny else steps,s,deadline,device,tiny))
                key=tuple(row[k] for k in ("init","train_hash","eval_hash"))
                if pair is not None and key!=pair:raise ValueError("unpaired input")
                pair=key
            except FloatingPointError as err:
                row.update(status="diverged",reason=str(err))
            except Exception as err:
                save(rows+[dict(row,status="interrupted",reason=str(err))])
                raise
            rows.append(row)
            save(rows)
            if phase=="smoke" and row["status"]!="finished":raise RuntimeError(row)
    fixed={m:[1] for m in SCREEN}
    for a in ARCH:group("smoke",a,SCREEN if a=="dense" else BASE,100,2,fixed)
    group("screen","dense",SCREEN,101,64,fixed)
    group("tune","dense",FINAL,102,96,{m:[1,4] for m in FINAL})
    frozen={}
    for m in FINAL:
        trials=[r for r in rows if r["phase"]=="tune" and r["method"]==m and r["status"]=="finished"]
        if not trials:raise RuntimeError("no finite recipe for "+m)
        frozen[m]=[min(trials,key=lambda r:(r["nll"],r["scale"]))["scale"]]
    for seed in (201,202,203):
        group("confirm","dense",FINAL,seed,192,frozen)
        for a in ARCH:
            if a!="dense":group("architecture",a,BASE,seed,192,frozen)
    return rows
