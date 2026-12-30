"""Actual official reference optimizer on tiny native grouped-query Qwen (CPU preflight)."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from qwen_orbit_adapter import QwenOrbitModel
from qwen_muont import QwenMuonT
import qwen_manuscript_plan as p


class MuonTAdapter(unittest.TestCase):
    def test_gqa_reference(self):
        torch.manual_seed(7)
        cfg=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
                        tie_word_embeddings=True,use_cache=False)
        cfg._attn_implementation="eager"
        model=QwenOrbitModel(Qwen3ForCausalLM(cfg)).train()
        opt=QwenMuonT(model,p.GRIDS["muont"][0],cpu_test=True)
        self.assertEqual(len(opt.groups),8)
        before=model.native.model.layers[0].self_attn.q_proj.weight.detach().clone()
        opt.zero_grad()
        for _ in range(2):
            x=torch.randint(0,128,(1,8))
            opt.begin_microbatch()
            loss=model(x,x).loss/2
            opt.end_microbatch()
            loss.backward()
        self.assertTrue(all(g["calls"]==2 and g["rows"]==16 for g in opt.groups))
        self.assertEqual(opt.groups[0]["gram"].shape,(32,32))
        self.assertEqual(opt.groups[3]["gram"].shape,(64,64))
        opt.step(2)
        self.assertFalse(torch.equal(before,model.native.model.layers[0].self_attn.q_proj.weight))
        self.assertTrue(all(torch.isfinite(q).all() for q in model.parameters()))
        self.assertTrue(all(g["gram"] is None for g in opt.groups))
        opt.close()


if __name__=="__main__":unittest.main()
