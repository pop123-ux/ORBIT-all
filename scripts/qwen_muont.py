"""Official Toner reference MuonT with complete native-Qwen projection routing.

Reference backend intentionally used: the upstream FastMuonT adapter rejects GQA.
Collect uncentered full FP32 input Grams, not diagonal approximations, over every
token in both microbatches. Shared QKV and gate/up inputs are collected once.
"""
from __future__ import annotations

import torch
from toner import MuonT
from qwen_manuscript_plan import TONER_CONFIG


class QwenMuonT:
    def __init__(self, model, hp, *, cpu_test=False):
        model.set_stat_collection(())
        self.groups = []
        self.handles = []
        self.active = False
        for layer in model.native.model.layers:
            a, m = layer.self_attn, layer.mlp
            for modules in ((a.q_proj,a.k_proj,a.v_proj),(a.o_proj,),
                            (m.gate_proj,m.up_proj),(m.down_proj,)):
                assert all(isinstance(z,torch.nn.Linear) and z.bias is None for z in modules)
                g = {"params":tuple(z.weight for z in modules),"gram":None,"rows":0,"calls":0}
                self.groups.append(g)
                self.handles.append(modules[0].register_forward_pre_hook(
                    lambda mod, args, group=g:self._observe(group,args[0])))
        matrix = [p for g in self.groups for p in g["params"]]
        ids = {id(p) for p in matrix}
        assert len(matrix)==len(ids)==7*len(model.native.model.layers)
        aux = [p for p in model.parameters() if id(p) not in ids]
        # Exactly the same auxiliary family policy as the frozen ORBIT/Muon:
        # tied input/output matrix gets decay; RMSNorm vectors do not.
        assert all(p.ndim==1 or p is model.native.get_input_embeddings().weight for p in aux)
        cfg = dict(TONER_CONFIG)
        if cpu_test: cfg["ns_mode"]="f32"
        self.matrix = MuonT(matrix,lr=hp["matrix_lr"],weight_decay=hp["weight_decay"],**cfg)
        self.aux = torch.optim.AdamW([
            {"params":[p for p in aux if p.ndim==2],"weight_decay":hp["weight_decay"]},
            {"params":[p for p in aux if p.ndim<2],"weight_decay":0.0},
        ],lr=hp["aux_lr"],betas=(.9,.95),eps=1e-8)
        self.param_groups = self.matrix.param_groups+self.aux.param_groups
        self.completed_steps=0

    @torch.no_grad()
    def _observe(self, group, x):
        if not self.active: return
        with torch.autocast(device_type=x.device.type,enabled=False):
            x=x.detach().reshape(-1,x.shape[-1]).float()
            # Accumulate without TF32 approximation; explicit full Gram.
            gram=x.T@x
            if group["gram"] is None: group["gram"]=gram
            else: group["gram"].add_(gram)
            group["rows"]+=x.shape[0]
            group["calls"]+=1

    def begin_microbatch(self):
        assert not self.active
        self.active=True

    def end_microbatch(self):
        assert self.active
        self.active=False

    def step(self, expected_microbatches):
        assert not self.active
        moments={}
        for g in self.groups:
            assert g["calls"]==expected_microbatches and g["rows"]>0, "missing or repeated input capture"
            mean=g["gram"].div_(g["rows"])
            for p in g["params"]:
                assert mean.shape==(p.shape[1],p.shape[1])
                moments[p]=mean
        self.matrix.update_statistics(moments)
        moments.clear()
        for g in self.groups: g.update(gram=None,rows=0,calls=0)
        self.matrix.step()
        self.aux.step()
        self.completed_steps+=1

    def zero_grad(self,set_to_none=True):
        self.matrix.zero_grad(set_to_none=set_to_none)
        self.aux.zero_grad(set_to_none=set_to_none)

    def close(self):
        for h in self.handles: h.remove()
        self.handles.clear()

    def diagnostics(self):
        return {"muont_completed_steps":self.completed_steps,
                "muont_shared_input_groups":len(self.groups)}
