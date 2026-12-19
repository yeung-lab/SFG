"""CPU regression tests, no weights or GPU probes.

The first block is the original flux2-sfg-20261107/test_sfg.py (the fake pipe now
also carries a scheduler, read for the step window). New blocks cover the search
knobs: single-stream processor, step window, layer subsets.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contextlib import contextmanager
from types import SimpleNamespace
import torch
from diffusers.models.transformers.transformer_flux2 import (
    Flux2Attention, Flux2AttnProcessor, Flux2ParallelSelfAttention, Flux2ParallelSelfAttnProcessor)
from image.flux2_sfg import Flux2SFGProcessor, Flux2SFGSingleProcessor, bridge_attention, install_sfg

torch.manual_seed(42)
torch.set_num_threads(1)
q, k, v = [torch.randn(2, 11, 2, 8) for _ in range(3)]
weights = ((q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) / 8**.5).softmax(-1)
base = (weights @ v.transpose(1, 2)).transpose(1, 2)
torch.testing.assert_close(bridge_attention(q, k, v, 4, 0, 0), base)
scaled = weights.clone()
scaled[:, :, 4:, :4] *= .65
scaled[:, :, :4, 4:] *= 1.45
expected = (scaled @ v.transpose(1, 2)).transpose(1, 2)
torch.testing.assert_close(bridge_attention(q, k, v, 4, .35, -.45), expected)

# The retained DC component of a square grid is its spatial mean per head.
dc = torch.zeros_like(v)
dc[:, 2:] = v[:, 2:].mean(dim=1, keepdim=True)
expected_dc = base.clone()
expected_dc[:, :2] += (weights[:, :, :2] @ dc.transpose(1, 2)).transpose(1, 2)
torch.testing.assert_close(bridge_attention(q, k, v, 2, 0., -1., dc_only=True), expected_dc)

attn = Flux2Attention(query_dim=16, heads=2, dim_head=8, added_kv_proj_dim=16)
native = Flux2AttnProcessor()
x, text = torch.randn(2, 7, 16), torch.randn(2, 4, 16)
angle = torch.randn(11, 8)
rope = (angle.cos(), angle.sin())
with torch.no_grad():
    for positional in (None, rope):
        a = native(attn, x, text, image_rotary_emb=positional)
        b = Flux2SFGProcessor(native, 0, 0)(attn, x, text, image_rotary_emb=positional)
        for lhs, rhs in zip(a, b):
            torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)

# Single-stream processor: zero scaling is bit-identical to native; scaling matches the
# explicit attention-weight construction on the [text, image] sequence.
single = Flux2ParallelSelfAttention(query_dim=16, heads=2, dim_head=8, out_dim=16, mlp_ratio=2.0)
native_single = Flux2ParallelSelfAttnProcessor()
joint = torch.cat([text, x], dim=1)
with torch.no_grad():
    for positional in (None, rope):
        a = native_single(single, joint, image_rotary_emb=positional)
        b = Flux2SFGSingleProcessor(native_single, 0, 0, {'text_len': 4})(single, joint, image_rotary_emb=positional)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    proj = single.to_qkv_mlp_proj(joint)
    qkv, mlp = proj.split([3 * single.inner_dim, proj.shape[-1] - 3 * single.inner_dim], dim=-1)
    sq, sk, sv = [t.unflatten(-1, (-1, 8)) for t in qkv.chunk(3, dim=-1)]
    sq, sk = single.norm_q(sq), single.norm_k(sk)
    w = ((sq.transpose(1, 2) @ sk.transpose(1, 2).transpose(-1, -2)) / 8**.5).softmax(-1)
    w[:, :, 4:, :4] *= .65
    w[:, :, :4, 4:] *= 1.45
    o = (w @ sv.transpose(1, 2)).transpose(1, 2).flatten(2, 3)
    want = single.to_out(torch.cat([o, single.mlp_act_fn(mlp)], dim=-1))
    got = Flux2SFGSingleProcessor(native_single, .35, -.45, {'text_len': 4})(single, joint)
    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-6)


class TinyTransformer:
    def __init__(self, blocks, singles=()):
        self.transformer_blocks = [SimpleNamespace(attn=a) for a in blocks]
        self.single_transformer_blocks = [SimpleNamespace(attn=a) for a in singles]
    @contextmanager
    def cache_context(self, name):
        yield
    def forward(self, hidden_states, encoder_hidden_states, return_dict=False):
        h = hidden_states
        for block in self.transformer_blocks:
            h = h + block.attn(h, encoder_hidden_states=encoder_hidden_states)[0]
        nt = encoder_hidden_states.shape[1]
        for block in self.single_transformer_blocks:
            h = h + block.attn(torch.cat([encoder_hidden_states, h], dim=1))[:, nt:]
        return (h,)


def fake_pipe(model):
    return SimpleNamespace(transformer=model, guidance_scale=4., do_classifier_free_guidance=True,
                           scheduler=SimpleNamespace(step_index=None))


# Original algebra test (one dual block, all steps).
model = TinyTransformer([attn])
pipe = fake_pipe(model)
with torch.no_grad():
    t = model.forward(x, text)[0]
    u = model.forward(x, text * 0)[0]
    p = x + Flux2SFGProcessor(native, .35, -.45)(attn, x, text)[0]
    state = install_sfg(pipe)
    with model.cache_context('cond'):
        corrected = model.forward(x, encoder_hidden_states=text, return_dict=False)[0]
    with model.cache_context('uncond'):
        uncond = model.forward(x, encoder_hidden_states=text * 0, return_dict=False)[0]
    torch.testing.assert_close(uncond, u, atol=0, rtol=0)
    torch.testing.assert_close(u+4*(corrected-u), u+4*(t-u)+7.5*(t-p), atol=2e-6, rtol=2e-6)
    assert state['conditional_calls'] == state['perturbed_calls'] == 1
    assert attn.processor is native or isinstance(attn.processor, Flux2AttnProcessor)

# Step window: perturbed pass only for steps in [2, 4); outside, the clean prediction is returned.
attn2 = Flux2Attention(query_dim=16, heads=2, dim_head=8, added_kv_proj_dim=16)
model = TinyTransformer([attn, attn2], [single])
pipe = fake_pipe(model)
with torch.no_grad():
    clean = model.forward(x, text)[0]
    state = install_sfg(pipe, omega=5.0, dual_layers=[1], single_layers=[0], start_step=2, end_step=4)
    for step in (None, 1, 2, 3, 4, 5):
        pipe.scheduler.step_index = step
        with model.cache_context('cond'):
            out = model.forward(x, encoder_hidden_states=text, return_dict=False)[0]
        if step in (2, 3):
            assert not torch.equal(out, clean)
        else:
            torch.testing.assert_close(out, clean, atol=0, rtol=0)
    assert state['steps_seen'] == [0, 1, 2, 3, 4, 5]
    assert state['conditional_calls'] == 6 and state['perturbed_calls'] == 2
    # Layer subset: dual block 0 untouched, dual block 1 and single block 0 perturbed.
    h0 = x + attn(x, encoder_hidden_states=text)[0]
    h1 = h0 + Flux2SFGProcessor(native, .35, -.45)(attn2, h0, text)[0]
    pert = h1 + Flux2SFGSingleProcessor(native_single, .35, -.45, {'text_len': 4})(
        single, torch.cat([text, h1], dim=1))[:, 4:]
    pipe.scheduler.step_index = 2
    with model.cache_context('cond'):
        out = model.forward(x, encoder_hidden_states=text, return_dict=False)[0]
    torch.testing.assert_close(out, clean + (5.0 / 4.0) * (clean - pert), atol=2e-6, rtol=2e-6)
    assert isinstance(attn2.processor, Flux2AttnProcessor) and not isinstance(attn2.processor, Flux2SFGProcessor)
    assert not isinstance(single.processor, Flux2SFGSingleProcessor)

# omega=0 baseline: identical tensor object path, no perturbed pass.
model = TinyTransformer([attn])
pipe = fake_pipe(model)
with torch.no_grad():
    clean = model.forward(x, text)[0]
    state = install_sfg(pipe, omega=0.0)
    with model.cache_context('cond'):
        out = model.forward(x, encoder_hidden_states=text, return_dict=False)[0]
    torch.testing.assert_close(out, clean, atol=0, rtol=0)
    assert state['conditional_calls'] == 1 and state['perturbed_calls'] == 0
# Norm clip (FLUX1 option) and orthogonal residual (CFGpp SD3.5 option), emulating the
# native pipeline order: cond call, then uncond call, then u + cfg*(c - u).
from image.flux2_sfg import flat_residual_ops
with torch.no_grad():
    for mode in ('raw', 'orthogonal'):
        model = TinyTransformer([attn])
        pipe = fake_pipe(model)
        t = model.forward(x, text)[0]
        u = model.forward(x, text * 0)[0]
        p = x + Flux2SFGProcessor(native, .35, -.45)(attn, x, text)[0]
        ratio = (t - p).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1)
        tau = 0.5 * ratio.min().item() if mode == 'raw' else 999.0
        state = install_sfg(pipe, omega=6.0, normclip_tau=tau, residual=mode)
        with model.cache_context('cond'):
            c2 = model.forward(x, encoder_hidden_states=text, return_dict=False)[0]
        with model.cache_context('uncond'):
            u2 = model.forward(x, encoder_hidden_states=text * 0, return_dict=False)[0]
        final = u2 + 4 * (c2 - u2)
        r = t - p
        if mode == 'raw':
            rn, tn = r.flatten(1).norm(dim=1), t.flatten(1).norm(dim=1)
            assert (rn > tau * tn).all(), 'test must exercise the clip'
            r = r * (tau * tn / rn)[:, None, None]
            assert state['orthogonal_applied'] == 0
        else:
            d = (t - u).flatten(1)
            rf = r.flatten(1)
            r = (rf - ((rf * d).sum(1) / (d * d).sum(1))[:, None] * d).reshape_as(r)
            assert state['orthogonal_applied'] == 1 and state['pending'] is None
            assert ((r.flatten(1) * d).sum(1).abs() < 1e-4 * r.flatten(1).norm(dim=1) * d.norm(dim=1)).all()
        torch.testing.assert_close(final, u + 4 * (t - u) + 6.0 * r, atol=2e-5, rtol=2e-5)
# CFG off (guidance_scale 1): only the conditional call exists; SFG-only = t + omega*(t - p).
with torch.no_grad():
    model = TinyTransformer([attn])
    pipe = SimpleNamespace(transformer=model, guidance_scale=1., do_classifier_free_guidance=False,
                           scheduler=SimpleNamespace(step_index=None))
    t = model.forward(x, text)[0]
    p = x + Flux2SFGProcessor(native, .35, -.35)(attn, x, text)[0]
    state = install_sfg(pipe, u_s=.35, u_x=-.35, omega=14.0)
    with model.cache_context('cond'):
        out = model.forward(x, encoder_hidden_states=text, return_dict=False)[0]
    torch.testing.assert_close(out, t + 14.0 * (t - p), atol=2e-5, rtol=2e-5)
    assert state['perturbed_calls'] == 1 and state['unconditional_calls'] == 0
# Low-pass residual: constant fields pass, the 2x2 checkerboard is removed, CFG algebra holds.
from image.flux2_sfg import lowpass_tokens
const = torch.ones(2, 64, 3)
torch.testing.assert_close(lowpass_tokens(const, 4), const)
hh, ww = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')
checker = ((hh + ww) % 2 * 2 - 1).float().reshape(1, 64, 1).repeat(2, 1, 3)
assert lowpass_tokens(checker, 2).abs().max() < 1e-6
with torch.no_grad():
    model = TinyTransformer([attn])
    pipe = fake_pipe(model)
    x9, text9 = torch.randn(2, 16, 16), torch.randn(2, 4, 16)
    t = model.forward(x9, text9)[0]
    u = model.forward(x9, text9 * 0)[0]
    p = x9 + Flux2SFGProcessor(native, .35, -.45)(attn, x9, text9)[0]
    state = install_sfg(pipe, omega=5.0, lowpass=2)
    with model.cache_context('cond'):
        c2 = model.forward(x9, encoder_hidden_states=text9, return_dict=False)[0]
    with model.cache_context('uncond'):
        u2 = model.forward(x9, encoder_hidden_states=text9 * 0, return_dict=False)[0]
    torch.testing.assert_close(u2 + 4 * (c2 - u2), u + 4 * (t - u) + 5.0 * lowpass_tokens(t - p, 2), atol=2e-5, rtol=2e-5)
# Round 5 text_scope: restrict the bridge scaling to a subset of text positions.
# (a) all-ones rows == original (bit-identical); (b) explicit weight construction for a row subset:
#     u_x scales only the selected text-query rows, u_s only the selected text-value columns.
rows_all = torch.ones(2, 4)
torch.testing.assert_close(bridge_attention(q, k, v, 4, .35, -.45, text_rows=rows_all),
                           bridge_attention(q, k, v, 4, .35, -.45), atol=0, rtol=0)
sel = torch.tensor([[1., 1., 0., 0.], [1., 0., 1., 0.]])
w2 = weights.clone()
for bi in range(2):
    for ti in range(4):
        if sel[bi, ti]:
            w2[bi, :, ti, 4:] *= 1.45      # selected text query reads image values x(1-u_x)
            w2[bi, :, 4:, ti] *= .65       # image queries read the selected text value x(1-u_s)
want = (w2 @ v.transpose(1, 2)).transpose(1, 2)
torch.testing.assert_close(bridge_attention(q, k, v, 4, .35, -.45, text_rows=sel), want, atol=2e-6, rtol=2e-6)
# (c) install_sfg(text_scope=...): the token mask comes from the pipeline's own tokenization of the positive
# prompt (encode_prompt wrapper); the empty negative prompt does not overwrite it; 'pad' is the complement.
class FakeTok:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return 'T ' + messages[0]['content']
    def __call__(self, text, return_tensors, padding, truncation, max_length):
        n = min(len(text.split()), max_length)
        return {'attention_mask': torch.tensor([[1] * n + [0] * (max_length - n)])}
for scope in ('content', 'pad'):
    model = TinyTransformer([attn])
    seen = []
    pipe = fake_pipe(model)
    pipe.tokenizer = FakeTok()
    pipe.encode_prompt = lambda prompt=None, **kw: seen.append(prompt) or prompt
    with torch.no_grad():
        t = model.forward(x, text)[0]
        state = install_sfg(pipe, omega=5.0, u_s=.35, u_x=-.45, text_scope=scope)
        pipe.encode_prompt(prompt='a b', max_sequence_length=4)   # positive: template + 2 words = 3 real tokens
        pipe.encode_prompt(prompt='', max_sequence_length=4)      # negative: must not overwrite the mask
        assert seen == ['a b', ''] and state['text_mask'].tolist() == [[True, True, True, False]]
        with model.cache_context('cond'):
            out = model.forward(x[:1], encoder_hidden_states=text[:1], return_dict=False)[0]
        r = torch.tensor([[1., 1., 1., 0.]]) if scope == 'content' else torch.tensor([[0., 0., 0., 1.]])
        proc = Flux2SFGProcessor(native, .35, -.45)
        proc.text_rows = r
        p1 = x[:1] + proc(attn, x[:1], text[:1])[0]
        torch.testing.assert_close(out, t[:1] + (5.0 / 4.0) * (t[:1] - p1), atol=2e-6, rtol=2e-6)
        assert state['scoped_rows'] == int(r.sum()) and state['scoped_total'] == 4
# (d) text_scope 'prompt' / 'template': the content tokens split by the offset mapping of the same tokenization into
# the prompt's own tokens and the chat-template tokens around them.
class FakeTokOffsets:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return '<|im_start|>user\n' + messages[0]['content'] + ' X'
    def __call__(self, text, return_tensors, padding, truncation, max_length, return_offsets_mapping=False):
        spans = [(0, 17)]
        i = 17
        for w in text[17:].split(' '):
            j = i + len(w) + (0 if i == 17 else 1)
            spans.append((i, j)); i = j
        spans = spans[:max_length]
        out = {'attention_mask': torch.tensor([[1] * len(spans) + [0] * (max_length - len(spans))])}
        if return_offsets_mapping:
            out['offset_mapping'] = torch.tensor([spans + [(0, 0)] * (max_length - len(spans))])
        return out
for scope, want_rows in (('prompt', [0., 1., 0., 0.]), ('template', [1., 0., 1., 0.])):
    model = TinyTransformer([attn])
    pipe = fake_pipe(model)
    pipe.tokenizer = FakeTokOffsets()
    pipe.encode_prompt = lambda prompt=None, **kw: prompt
    with torch.no_grad():
        t = model.forward(x, text)[0]
        state = install_sfg(pipe, omega=5.0, u_s=.35, u_x=-.45, text_scope=scope)
        pipe.encode_prompt(prompt='a', max_sequence_length=4)   # head, 'a', ' X', pad
        pipe.encode_prompt(prompt='', max_sequence_length=4)
        assert state['text_mask'].float().tolist() == [want_rows], state['text_mask']
        with model.cache_context('cond'):
            out = model.forward(x[:1], encoder_hidden_states=text[:1], return_dict=False)[0]
        proc = Flux2SFGProcessor(native, .35, -.45)
        proc.text_rows = torch.tensor([want_rows])
        p1 = x[:1] + proc(attn, x[:1], text[:1])[0]
        torch.testing.assert_close(out, t[:1] + (5.0 / 4.0) * (t[:1] - p1), atol=2e-6, rtol=2e-6)
# (e) with the real FLUX.2-klein tokenizer (if present): prompt and template partition content; template = 12 tokens.
_tok_dir = __import__('os').environ.get('FLUX2_TOKENIZER', 'no-local-tokenizer')
import os
if os.path.isdir(_tok_dir):
    from image.flux2_sfg import prompt_token_mask
    from transformers import AutoTokenizer
    class _P: pass
    tp = _P(); tp.tokenizer = AutoTokenizer.from_pretrained(_tok_dir)
    for pr in ('a green backpack and a pig', 'The red hat was on top of the brown coat rack.', 'user'):
        c = prompt_token_mask(tp, pr, 512, 'content'); a = prompt_token_mask(tp, pr, 512, 'prompt')
        b = prompt_token_mask(tp, pr, 512, 'template')
        assert torch.equal(a | b, c) and not (a & b).any() and int(b.sum()) == 12, (pr, int(a.sum()), int(b.sum()))
        ids = tp.tokenizer(tp.tokenizer.apply_chat_template([{'role': 'user', 'content': pr}], tokenize=False,
                           add_generation_prompt=True, enable_thinking=False), padding='max_length', max_length=512,
                           truncation=True, return_tensors='pt')['input_ids'][0]
        assert tp.tokenizer.decode(ids[a[0]]) == pr, tp.tokenizer.decode(ids[a[0]])
    print('real tokenizer: prompt/template partition OK')
# Round 5 phases: (a) a single phase == the original window arguments, bit-identical; (b) two phases with different
# u_x / omega per step window: each step equals the single-setting install for its phase; outside: clean.
def run_steps(st_pipe, model, steps):
    outs = []
    for step in steps:
        st_pipe.scheduler.step_index = step
        with model.cache_context('cond'):
            outs.append(model.forward(x, encoder_hidden_states=text, return_dict=False)[0])
    return outs
with torch.no_grad():
    steps = (None, 1, 2, 3, 4, 5)
    m1 = TinyTransformer([attn]); p1 = fake_pipe(m1)
    install_sfg(p1, u_s=0.1, u_x=-0.45, omega=5.0, start_step=1, end_step=4)
    ref = run_steps(p1, m1, steps)
    m2 = TinyTransformer([attn]); p2 = fake_pipe(m2)
    install_sfg(p2, phases=[{'start': 1, 'end': 4, 'u_s': 0.1, 'u_x': -0.45, 'omega': 5.0}])
    for a, b in zip(ref, run_steps(p2, m2, steps)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    m3 = TinyTransformer([attn]); p3 = fake_pipe(m3)
    st3 = install_sfg(p3, phases=[{'start': 0, 'end': 2, 'u_x': -0.45, 'omega': 5.0}, {'start': 2, 'end': None, 'u_x': 0.3, 'omega': 3.0}])
    two = run_steps(p3, m3, (None, 1, 2, 3))
    ma = TinyTransformer([attn]); pa = fake_pipe(ma); install_sfg(pa, u_s=0.0, u_x=-0.45, omega=5.0)
    mb = TinyTransformer([attn]); pb = fake_pipe(mb); install_sfg(pb, u_s=0.0, u_x=0.3, omega=3.0)
    want = run_steps(pa, ma, (None, 1)) + run_steps(pb, mb, (2, 3))
    for a, b in zip(two, want):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert st3['perturbed_calls'] == 4
print('PASS: exact cross-message scaling (dual and single); zero-SFG native/RoPE equivalence; '
      'CFG algebra; unconditional isolation; step window; layer subsets; omega=0 identity; '
      'norm clip; orthogonal residual; CFG-off SFG-only; low-pass residual; text_scope (all/content/pad/prompt/template); phases')
