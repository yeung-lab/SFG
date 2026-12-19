"""One CPU training step with a randomly initialized SD3 transformer."""
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from diffusers import SD3Transformer2DModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_sd3_lora import (PRESET, SD3LoRAAdapter, adapter_forward, capture_attn_processors,
                            distillation_loss)

torch.manual_seed(42)
torch.set_num_threads(1)
base = SD3Transformer2DModel(sample_size=8, patch_size=2, in_channels=4, num_layers=2,
                            attention_head_dim=8, num_attention_heads=2, joint_attention_dim=16,
                            caption_projection_dim=16, pooled_projection_dim=16, out_channels=4,
                            pos_embed_max_size=8).eval().requires_grad_(False)
fresh = copy.deepcopy(base)
adapter = SD3LoRAAdapter(base)
processors = capture_attn_processors(base)
inputs = torch.randn(2, 4, 8, 8), torch.tensor([300, 700]), torch.randn(2, 5, 16), torch.randn(2, 16)
opt = torch.optim.AdamW(adapter.trainable_parameters(), lr=1e-4, weight_decay=0.)
initial = adapter_forward(adapter, *inputs).detach()
loss = distillation_loss(adapter, inputs, processors, SimpleNamespace(**PRESET))
assert torch.isfinite(loss) and loss.item() > 0
assert all(attn.processor is p for attn, p in processors)
loss.backward()
opt.step()
updated = adapter_forward(adapter, *inputs).detach()
assert not torch.equal(initial, updated)
with TemporaryDirectory() as out:
    adapter.save_adapter(out)
    restored = SD3LoRAAdapter.load_adapter(fresh, out)
    torch.testing.assert_close(updated, adapter_forward(restored, *inputs))
print("PASS: guided velocity, LoRA update, processor restoration and checkpoint reload")
