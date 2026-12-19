"""Native HF Qwen3 model with ORBIT-all role/metric hooks and half-split rotary coordinates.

The forward pass remains Qwen3ForCausalLM. The frozen upstream ORBIT-all optimizer
is subclassed only to change Q/K coordinate packing; all other roles use upstream
update rules. The Q/K metric is a tractable post-normalization moment approximation,
not the full pullback through Q/K RMSNorm.
"""
from __future__ import annotations

from types import SimpleNamespace
import torch
from torch import nn
from orbit_all.model import FunctionalAttention, SwiGLU, _ema_
from orbit_all.optimizer import OrbitAll
from orbit_all.geometry import inverse_metric_power_2x2, restore_joint_frobenius
from orbit_all.production_optimizers import build_production_optimizer


def pack_halves(rows, heads, frequencies):
    shaped=rows.reshape(heads,2,frequencies,-1)
    return shaped.transpose(1,2).contiguous()


def unpack_halves(packed, original):
    return packed.transpose(1,2).contiguous().reshape_as(original)


class AttentionStats(nn.Module):
    qk_metrics=FunctionalAttention.qk_metrics
    vo_metrics=FunctionalAttention.vo_metrics
    _rotation=FunctionalAttention._rotation

    def __init__(self,cfg,inv_freq):
        super().__init__()
        self.config=SimpleNamespace(stats_beta=.95)
        self.n_head=cfg.num_attention_heads
        self.n_kv_head=cfg.num_key_value_heads
        self.head_dim=cfg.head_dim
        self.n_freq=self.head_dim//2
        self.group_size=self.n_head//self.n_kv_head
        self.register_buffer("fixed_inv_freq",inv_freq.detach().float().clone(),persistent=False)
        eye=torch.eye(2).view(1,1,2,2)
        for k,n in (("q",self.n_head),("k",self.n_kv_head)):
            self.register_buffer(k+"_second",eye.repeat(n,self.n_freq,1,1),persistent=False)
            self.register_buffer(k+"_seen",torch.zeros((),dtype=torch.long),persistent=False)
        for k,n in (("v",self.n_kv_head),("context",self.n_head)):
            self.register_buffer(k+"_second",torch.ones(n,self.head_dim),persistent=False)
            self.register_buffer(k+"_seen",torch.zeros((),dtype=torch.long),persistent=False)
        self.collect_qk=False
        self.collect_vo=False

    def inv_freq(self):
        return self.fixed_inv_freq

    @torch.no_grad()
    def qk(self,kind,x):
        if not (self.training and self.collect_qk):
            return
        assert x.ndim==4 and x.shape[-1]==self.head_dim
        # HF Qwen norm output is [batch, token, head, head_dim]; Qwen
        # rotate_half pairs frequency i with i+head_dim/2, not adjacent rows.
        pairs=torch.stack((x[..., :self.n_freq],x[..., self.n_freq:]),dim=-1).float()
        second=torch.einsum("bthfi,bthfj->hfij",pairs,pairs)/max(1,x.shape[0]*x.shape[1])
        target=getattr(self,kind+"_second"); seen=getattr(self,kind+"_seen")
        _ema_(target,second,.95,seen)
        seen.add_(1)

    @torch.no_grad()
    def vo(self,kind,x):
        if not (self.training and self.collect_vo):
            return
        h=self.n_kv_head if kind=="v" else self.n_head
        v=x.detach().float().reshape(*x.shape[:-1],h,self.head_dim).square().mean(dim=(0,1))
        target=getattr(self,kind+"_second"); seen=getattr(self,kind+"_seen")
        _ema_(target,v,.95,seen)
        seen.add_(1)


class MLPStats(nn.Module):
    _update_stats=SwiGLU._update_stats

    def __init__(self,width):
        super().__init__()
        self.config=SimpleNamespace(stats_beta=.95)
        for key in ("gate_metric","up_metric","down_metric"):
            self.register_buffer(key,torch.ones(width),persistent=False)
        self.register_buffer("stats_seen",torch.zeros((),dtype=torch.long),persistent=False)
        self.collect_stats=False
        self.gate=None
        self.up=None

    def capture(self,which,x):
        if self.training and self.collect_stats:
            setattr(self,which,x.detach())

    def down(self,x):
        if self.training and self.collect_stats:
            assert self.gate is not None and self.up is not None
            self._update_stats(self.gate,self.up,x.detach())
        self.gate=self.up=None


class QwenOrbitModel(nn.Module):
    def __init__(self,native):
        super().__init__()
        self.native=native
        cfg=native.config
        assert cfg.model_type=="qwen3" and cfg.tie_word_embeddings and not cfg.use_cache
        assert native.get_input_embeddings().weight is native.get_output_embeddings().weight
        self.attn_stats=nn.ModuleList()
        self.mlp_stats=nn.ModuleList()
        self.register_buffer("token_frequency",torch.full((cfg.vocab_size,),1/cfg.vocab_size),persistent=False)
        self.register_buffer("token_stats_seen",torch.zeros((),dtype=torch.long),persistent=False)
        self.collect_embedding=False
        self._hooks=[]
        for layer in native.model.layers:
            a,m=layer.self_attn,layer.mlp
            ast=AttentionStats(cfg,native.model.rotary_emb.inv_freq)
            mst=MLPStats(cfg.intermediate_size)
            self.attn_stats.append(ast); self.mlp_stats.append(mst)
            self._hooks.extend([
                a.q_norm.register_forward_hook(lambda mod,args,out,s=ast:s.qk("q",out.detach())),
                a.k_norm.register_forward_hook(lambda mod,args,out,s=ast:s.qk("k",out.detach())),
                a.v_proj.register_forward_hook(lambda mod,args,out,s=ast:s.vo("v",out)),
                a.o_proj.register_forward_pre_hook(lambda mod,args,s=ast:s.vo("context",args[0])),
                m.gate_proj.register_forward_hook(lambda mod,args,out,s=mst:s.capture("gate",out)),
                m.up_proj.register_forward_hook(lambda mod,args,out,s=mst:s.capture("up",out)),
                m.down_proj.register_forward_pre_hook(lambda mod,args,s=mst:s.down(args[0])),
            ])
        self.set_stat_collection(())

    def set_stat_collection(self,families):
        families=set(families)
        self.collect_embedding="embedding" in families
        for a,m in zip(self.attn_stats,self.mlp_stats):
            a.collect_qk="qk" in families
            a.collect_vo="vo" in families
            m.collect_stats="swiglu" in families

    def functional_roles(self):
        r={k:[] for k in ("qk","vo","swiglu","embedding","rope","moe")}
        r["embedding"].append({"weight":self.native.get_input_embeddings().weight,"module":self})
        for i,(l,a,m) in enumerate(zip(self.native.model.layers,self.attn_stats,self.mlp_stats)):
            r["qk"].append({"layer":i,"q":l.self_attn.q_proj.weight,"k":l.self_attn.k_proj.weight,"module":a})
            r["vo"].append({"layer":i,"v":l.self_attn.v_proj.weight,"o":l.self_attn.o_proj.weight,"module":a})
            r["swiglu"].append({"layer":i,"gate":l.mlp.gate_proj.weight,"up":l.mlp.up_proj.weight,
                                "down":l.mlp.down_proj.weight,"module":m})
        return r

    def forward(self,input_ids,labels):
        if self.training and self.collect_embedding:
            with torch.no_grad():
                flat=torch.cat((input_ids.reshape(-1),labels.reshape(-1)))
                counts=torch.bincount(flat,minlength=self.native.config.vocab_size).float()
                _ema_(self.token_frequency,counts/counts.sum().clamp_min(1),.95,self.token_stats_seen)
                self.token_stats_seen.add_(1)
        return self.native(input_ids=input_ids,labels=labels,use_cache=False)


class QwenOrbit(OrbitAll):
    @torch.no_grad()
    def _apply_qk(self,candidates):
        if "qk" not in self.families:
            return
        for rec in self._roles["qk"]:
            q,k,module=rec["q"],rec["k"],rec["module"]
            if id(q) not in candidates or id(k) not in candidates:
                continue
            q0,k0=candidates[id(q)],candidates[id(k)]
            mq,mk=module.qk_metrics(self.deltas,rotate=True,eps=self.metric_eps)
            tq,cq=inverse_metric_power_2x2(mq.to(q0.device),power=self.functional_power,
                    eps=self.metric_eps,condition_cap=self.metric_condition_cap)
            tk,ck=inverse_metric_power_2x2(mk.to(k0.device),power=self.functional_power,
                    eps=self.metric_eps,condition_cap=self.metric_condition_cap)
            qv=pack_halves(q0.float(),module.n_head,module.n_freq)
            kv=pack_halves(k0.float(),module.n_kv_head,module.n_freq)
            q1=unpack_halves(torch.einsum("hfab,hfbi->hfai",tq,qv),q0)
            k1=unpack_halves(torch.einsum("hfab,hfbi->hfai",tk,kv),k0)
            q1,k1=restore_joint_frobenius((q0,k0),(q1,k1))
            candidates[id(q)],candidates[id(k)]=q1.to(q0.dtype),k1.to(k0.dtype)
            self._record("qk_condition",torch.cat((cq.flatten(),ck.flatten())).mean())


def build_optimizer(model,method,hp,shared):
    if method=="adamw":
        model.set_stat_collection(())
        return build_production_optimizer(model,method,hp,shared)
    return QwenOrbit(model,mode=method,**{k:hp[k] for k in ("matrix_lr","aux_lr","weight_decay")},**shared)
