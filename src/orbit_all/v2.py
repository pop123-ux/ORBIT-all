"""Experimental native ResearchLM variants. No existing optimizer is modified."""
import torch
from .optimizer import OrbitAll
from .geometry import inverse_metric_power_2x2, restore_joint_frobenius, newton_schulz

VARIANTS = ("orbit_all_fast","orbit_qk_fast","orbit_adaptive","orbit_pre",
            "orbit_sandwich","orbit_trust","orbit_v2")


class OrbitV2(OrbitAll):
    def __init__(self, model, variant, refresh=4, **kwargs):
        if variant not in VARIANTS or refresh < 1:
            raise ValueError(variant)
        super().__init__(model, mode="orbit_qk" if variant=="orbit_qk_fast" else "orbit_all", **kwargs)
        self.variant = variant
        if variant=="orbit_v2":
            self.families=self.families-{"embedding"}
            model.set_stat_collection(self.families)
        self.refresh = refresh if variant=="orbit_v2" else 1
        self.iteration = 0
        self.cache = {}
        self.lookup = {}
        for rec in self._roles["qk"]:
            for name in ("q","k"):
                self.lookup[id(rec[name])] = rec["module"], name

    def _record(self, key, value):
        # Keep sums on device until the reporting boundary.
        value = value.detach().float().mean() if torch.is_tensor(value) else value
        self._diagnostic_sum[key] = self._diagnostic_sum.get(key,0.) + value
        self._diagnostic_count[key] = self._diagnostic_count.get(key,0) + 1

    def diagnostics(self, *, reset=False):
        return {k:float(v) for k,v in super().diagnostics(reset=reset).items()}

    def prepare(self):
        # Call before forward. V2 samples activations on refresh steps only.
        active = self.iteration % self.refresh == 0
        self.model.set_stat_collection(self.families if active else ())

    @staticmethod
    def transform(t, x):
        return (t @ x.reshape(*t.shape[:2],2,-1)).reshape_as(x)

    def _spectral_candidate(self, param, group):
        if self.variant not in ("orbit_pre","orbit_sandwich") or id(param) not in self.lookup:
            return super()._spectral_candidate(param,group)
        mod,name = self.lookup[id(param)]
        grad = param.grad
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(grad)
        buf = state["momentum_buffer"].mul_(group["momentum"]).add_(grad)
        x = grad.add(buf,alpha=group["momentum"])
        x = self.transform(self.cache[mod,name][0],x)
        return newton_schulz(x,group["ns_steps"]).mul_(max(1.,x.size(0)/x.size(1))**.5).to(param.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("use explicit forward/backward")
        if self.variant not in ("orbit_all_fast","orbit_qk_fast") and self.iteration % self.refresh==0:
            for rec in self._roles["qk"]:
                mod=rec["module"]
                for name,g in zip(("q","k"),mod.qk_metrics(self.deltas,eps=self.metric_eps)):
                    power=.5 if self.variant=="orbit_sandwich" else 1.
                    t,c=inverse_metric_power_2x2(g,power=power,eps=self.metric_eps,
                                                 condition_cap=self.metric_condition_cap)
                    self.cache[mod,name]=(t,g)
                    self._record("qk_condition",c)
        super().step()
        self.iteration+=1

    def _apply_qk(self,candidates):
        if self.variant in ("orbit_all_fast","orbit_qk_fast"):
            return super()._apply_qk(candidates)
        if self.variant=="orbit_pre":
            return
        for rec in self._roles["qk"]:
            mod=rec["module"]
            ids=[id(rec[k]) for k in ("q","k")]
            if not all(i in candidates for i in ids):
                continue
            base=tuple(candidates[i] for i in ids)
            metrics=[self.cache[mod,k] for k in ("q","k")]
            proposal=restore_joint_frobenius(base,tuple(self.transform(t,x) for (t,_),x in zip(metrics,base)))
            self.blend("qk",base,proposal,ids,candidates,[g for _,g in metrics])

    def blend(self,family,base,proposal,ids,candidates,metrics=None):
        # Joint gate couples all projections of one role in one layer.
        diff=[y-x for x,y in zip(base,proposal)]
        def energy(xs):
            if metrics is None:
                return sum(x.square().sum() for x in xs)
            return sum((x*self.transform(g,x)).sum() for g,x in zip(metrics,xs))
        ratio=(energy(diff).clamp_min(0)/energy(base).clamp_min(1e-20)).sqrt()
        alpha=torch.ones_like(ratio)
        if self.variant in ("orbit_adaptive","orbit_v2"):
            # Relative correction size is a proxy for geometry's effect, not confidence.
            alpha=(ratio/(ratio+.25))*min(1.,(self.iteration+1)/16)
        if self.variant in ("orbit_trust","orbit_v2"):
            alpha=torch.minimum(alpha,.25/ratio.clamp_min(1e-12))
        self._record(family+"_alpha",alpha)
        self._record(family+"_relative_change",alpha*ratio)
        for i,x,d in zip(ids,base,diff):
            candidates[i]=x+alpha*d

    def _family(self,family,keys,fn,candidates):
        if self.variant not in ("orbit_adaptive","orbit_trust","orbit_v2"):
            return fn(candidates)
        before=candidates.copy()
        fn(candidates)
        for rec in self._roles[family]:
            ids=[id(rec[k]) for k in keys]
            if all(i in before for i in ids):
                self.blend(family,[before[i] for i in ids],[candidates[i] for i in ids],ids,candidates)

    def _apply_vo(self,c):
        self._family("vo",("v","o"),super()._apply_vo,c)

    def _apply_swiglu(self,c):
        self._family("swiglu",("gate","up","down"),super()._apply_swiglu,c)

    def _apply_moe(self,c):
        self._family("moe",("router",),super()._apply_moe,c)

    def _apply_embedding(self,c):
        # Avoid full vocabulary corrections in V2. Same Adam path as Muon.
        if self.variant!="orbit_v2":
            self._family("embedding",("weight",),super()._apply_embedding,c)
