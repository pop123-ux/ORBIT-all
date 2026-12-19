"""Require actual torch + Transformers + frozen upstream; run on CPU preflight."""
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import rotate_half
from qwen_orbit_adapter import QwenOrbitModel, pack_halves, unpack_halves, build_optimizer
import qwen_budget_plan as plan


class AdapterTests(unittest.TestCase):
    def native(self):
        cfg=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
                        tie_word_embeddings=True,use_cache=False)
        cfg._attn_implementation="eager"
        return Qwen3ForCausalLM(cfg)

    def test_correct_half_pairing(self):
        a=torch.arange(16.).reshape(8,2)
        q=pack_halves(a,1,4)
        self.assertTrue(torch.equal(q[0,0,0],a[0]))
        self.assertTrue(torch.equal(q[0,0,1],a[4]))
        self.assertTrue(torch.equal(unpack_halves(q,a),a))
        rotated=torch.stack((-q[:,:,1],q[:,:,0]),dim=2)
        self.assertTrue(torch.equal(unpack_halves(rotated,a).T,rotate_half(a.T)))

    def test_native_forward_and_collection(self):
        native=self.native().eval()
        x=torch.arange(8).view(1,8)
        with torch.no_grad():before=native(input_ids=x,labels=x,use_cache=False).logits
        model=QwenOrbitModel(native).eval()
        model.set_stat_collection(("qk","vo","swiglu","embedding"))
        with torch.no_grad():after=model(x,x).logits
        self.assertTrue(torch.equal(before,after))
        model.train()
        out=model(x,x)
        out.loss.backward()
        self.assertTrue(all(int(a.q_seen)>0 and int(a.k_seen)>0 and int(a.v_seen)>0 and int(a.context_seen)>0
                            for a in model.attn_stats))
        self.assertTrue(all(int(m.stats_seen)>0 for m in model.mlp_stats))
        self.assertGreater(int(model.token_stats_seen),0)
        self.assertEqual(len(model.functional_roles()["qk"]),2)
        self.assertIs(native.get_input_embeddings().weight,native.get_output_embeddings().weight)

    def test_optimizer_smoke_all_methods(self):
        for method in plan.METHODS:
            torch.manual_seed(7)
            model=QwenOrbitModel(self.native()).train()
            opt=build_optimizer(model,method,plan.GRIDS[method][0],plan.SHARED)
            x=torch.randint(0,128,(1,8))
            loss=model(x,x).loss
            loss.backward();opt.step();opt.zero_grad(set_to_none=True)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__=="__main__":unittest.main()
