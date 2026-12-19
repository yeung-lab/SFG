"""PAG / SEG / S2-Guidance on FLUX.2-klein-base-9B on top of the native true-CFG pipeline.

Mechanism (same as flux2_sfg.install_sfg, the code behind the existing FLUX2 CFG+SFG results): the transformer forward
is wrapped. On the conditional call (cache_context 'cond') of an active denoising step an extra *perturbed* forward of
the same inputs is run, and the conditional output c is returned as c + (s / cfg) * (c - p). The pipeline's native
combination then gives  u + cfg * (c' - u) = u + cfg * (c - u) + s * (c - p).
  - PAG: official CFG combination (KU-CVLAB pipeline and diffusers PAG: uncond + cfg (text - uncond) + pag (text - perturb)).
  - SEG: official CFG combination (SEG-SDXL pipeline_seg.py 'both' branch: text + (cfg - 1)(text - uncond) + seg (text - text_perturb)).
  - S2-Guidance: paper Eq. 4 subtracts w * D_hat(x|c, m_t); here the sub-network term is taken relative to the conditional
    prediction, + w (D(x|c) - D_hat(x|c, m_t)) = Eq. 4 + w D(x|c), so that the prediction keeps its scale (see README).
Unconditional calls are untouched. scale == 0 -> no perturbed pass at all, output identical to plain CFG.

method   perturbed conditional pass
pag      Identity self-attention among the GENERATED-image tokens in the chosen blocks: each generated-image query attends
         to itself plus every conditioning key (text, and the reference-image tokens when editing); text and reference
         query rows are unchanged. On text-to-image this is exactly the mask of diffusers PAGJointAttnProcessor2_0
         (image-image block -inf except the diagonal, image<->text kept).
seg      Generated-image queries of the chosen blocks blurred over their latent grid (official kernel: Gaussian,
         size ceil(6 sigma)+1, official gaussian_blur_2d; sigma > 9999 -> infinite blur = every query replaced by the mean
         query, official default 9999999). Applied after q-norm and RoPE: with RoPE the energy is (R_i q_i).(R_j k_j), so a
         blur of the rotated queries over query positions is exactly a blur of the attention energy over query positions,
         which is what SEG blurs (and infinite blur gives literally identical queries = 'uniform queries').
s2       Stochastic block dropping: at every denoising step one random set of k blocks (global block order = 8 dual-stream
         then 24 single-stream; candidates [s2_start, 32)) is skipped (identity) in the perturbed pass. Fresh draw per step,
         from a per-image CPU generator seeded by the sampler (set_seed), independent of the noise generator.

Exact prefix reuse (speed only, no numerical change): every block before the first perturbed / dropped block sees the
same inputs in the clean and the perturbed pass, so its clean output is recorded and replayed in the perturbed pass.
g24_check.py verifies that the replayed perturbed output equals the fully recomputed one.
"""
from contextlib import contextmanager
import math
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_flux2 import (
    Flux2AttnProcessor, Flux2ParallelSelfAttnProcessor, _get_qkv_projections,
    apply_rotary_emb, dispatch_attention_fn,
)

INF_BLUR_THRESHOLD = 9999.0


def gaussian_blur_2d(img, kernel_size, sigma):
    """Verbatim from SusungHong/SEG-SDXL pipeline_seg.py (cf8256d)."""
    height = img.shape[-1]
    kernel_size = min(kernel_size, height - (height % 2 - 1))
    ksize_half = (kernel_size - 1) * 0.5
    x = torch.linspace(-ksize_half, ksize_half, steps=kernel_size)
    pdf = torch.exp(-0.5 * (x / sigma).pow(2))
    x_kernel = pdf / pdf.sum()
    x_kernel = x_kernel.to(device=img.device, dtype=img.dtype)
    kernel2d = torch.mm(x_kernel[:, None], x_kernel[None, :])
    kernel2d = kernel2d.expand(img.shape[-3], 1, kernel2d.shape[0], kernel2d.shape[1])
    padding = [kernel_size // 2, kernel_size // 2, kernel_size // 2, kernel_size // 2]
    img = F.pad(img, padding, mode="reflect")
    img = F.conv2d(img, kernel2d, groups=img.shape[-3])
    return img


def seg_queries(query, nt, ng, grid, sigma):
    """Blur the generated-image query rows [nt, nt+ng) of a (B, S, H, D) query over their (h, w) row-major grid."""
    h, w = grid
    assert h * w == ng
    qg = query[:, nt:nt + ng]
    b, _, heads, dim = qg.shape
    x = qg.permute(0, 2, 3, 1).reshape(b, heads * dim, h, w)
    if sigma > INF_BLUR_THRESHOLD or sigma <= 0:
        x = x.float().mean(dim=(-2, -1), keepdim=True).expand(b, heads * dim, h, w)
    else:
        kernel_size = math.ceil(6 * sigma) + 1 - math.ceil(6 * sigma) % 2
        x = gaussian_blur_2d(x, kernel_size, sigma)
    qg = x.reshape(b, heads, dim, ng).permute(0, 3, 1, 2).to(query.dtype)
    out = query.clone()
    out[:, nt:nt + ng] = qg
    return out


def pag_attention(query, key, value, nt, ng, backend=None, parallel_config=None):
    """Joint attention where generated-image rows attend only to {themselves} + all conditioning keys.

    (B, S, H, D) layout, sequence = [text (nt), generated image (ng), reference image (rest)].
    """
    s = query.shape[1]
    out = torch.empty_like(query)
    other = torch.cat([query[:, :nt], query[:, nt + ng:]], dim=1)
    o_other = dispatch_attention_fn(other, key, value, attn_mask=None, backend=backend, parallel_config=parallel_config)
    out[:, :nt] = o_other[:, :nt]
    out[:, nt + ng:] = o_other[:, nt:]
    mask = torch.zeros(ng, s, dtype=torch.bool, device=query.device)
    mask[:, :nt] = True
    mask[:, nt + ng:] = True
    idx = torch.arange(ng, device=query.device)
    mask[idx, nt + idx] = True
    og = F.scaled_dot_product_attention(query[:, nt:nt + ng].transpose(1, 2), key.transpose(1, 2),
                                        value.transpose(1, 2), attn_mask=mask[None, None])
    out[:, nt:nt + ng] = og.transpose(1, 2).to(out.dtype)
    return out


def perturbed_attention(query, key, value, nt, state, attention_mask, backend, parallel_config):
    assert attention_mask is None, 'FLUX2 joint attention is expected to run without a mask'
    ng = state['n_gen']
    if state['method'] == 'pag':
        return pag_attention(query, key, value, nt, ng, backend, parallel_config)
    if state['method'] == 'seg':
        query = seg_queries(query, nt, ng, state['grid'], state['seg_sigma'])
        return dispatch_attention_fn(query, key, value, attn_mask=None, backend=backend, parallel_config=parallel_config)
    raise ValueError(state['method'])


class G24DualProcessor(Flux2AttnProcessor):
    """Flux2AttnProcessor with the perturbed joint attention (dual-stream block)."""
    def __init__(self, original, state):
        super().__init__()
        self.state = state
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        assert encoder_hidden_states is not None
        q, k, v, tq, tk, tv = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        q, k, v, tq, tk, tv = [x.unflatten(-1, (-1, attn.head_dim)) for x in (q, k, v, tq, tk, tv)]
        q, k = attn.norm_q(q), attn.norm_k(k)
        tq, tk = attn.norm_added_q(tq), attn.norm_added_k(tk)
        q, k, v = [torch.cat(pair, dim=1) for pair in ((tq, q), (tk, k), (tv, v))]
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        nt = encoder_hidden_states.shape[1]
        out = perturbed_attention(q, k, v, nt, self.state, attention_mask,
                                  self._attention_backend, self._parallel_config)
        out = out.flatten(2, 3).to(q.dtype)
        text, image = out.split_with_sizes([nt, out.shape[1] - nt], dim=1)
        return attn.to_out[1](attn.to_out[0](image)), attn.to_add_out(text)


class G24SingleProcessor(Flux2ParallelSelfAttnProcessor):
    """Flux2ParallelSelfAttnProcessor with the perturbed joint attention (single-stream block, [text, image] input)."""
    def __init__(self, original, state):
        super().__init__()
        self.state = state
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv_dim = 3 * attn.inner_dim
        mlp_dim = attn.mlp_hidden_dim * attn.mlp_mult_factor
        local_qkv = hidden_states.shape[-1] * qkv_dim // (qkv_dim + mlp_dim)
        qkv, mlp_hidden_states = torch.split(hidden_states, [local_qkv, hidden_states.shape[-1] - local_qkv], dim=-1)
        query, key, value = [x.unflatten(-1, (-1, attn.head_dim)) for x in qkv.chunk(3, dim=-1)]
        query, key = attn.norm_q(query), attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        out = perturbed_attention(query, key, value, self.state['text_len'], self.state, attention_mask,
                                  self._attention_backend, self._parallel_config)
        out = out.flatten(2, 3).to(query.dtype)
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        return attn.to_out(torch.cat([out, mlp_hidden_states], dim=-1))


def parse_blocks(spec, n_dual, n_single):
    """'d3,s8' style list -> global indices (dual i -> i, single j -> n_dual + j); 'mid' = global block n_total // 2."""
    total = n_dual + n_single
    if spec in ('mid', 'middle'):
        return [total // 2]
    out = []
    for tok in spec.split(','):
        tok = tok.strip()
        if tok[0] == 'd':
            i = int(tok[1:]); assert 0 <= i < n_dual; out.append(i)
        elif tok[0] == 's':
            j = int(tok[1:]); assert 0 <= j < n_single; out.append(n_dual + j)
        else:
            g = int(tok); assert 0 <= g < total; out.append(g)
    assert len(set(out)) == len(out), spec
    return sorted(out)


def install_guidance(pipe, method='none', scale=0.0, blocks='mid', seg_sigma=9999999.0, s2_k=3, s2_start=1,
                     start_step=0, end_step=None, prefix_reuse=True, s2_form='residual'):
    """method in none|pag|seg|s2. Returns the state dict (counters, set_seed for s2, uninstall, diagnostics).

    s2_form 'residual' (used for every run): + w (c - p). 'literal' (g24_check.py demonstration only): paper Eq. 4 as
    printed, - w p, i.e. the conditional output is returned as c - (w / cfg) p.
    """
    assert s2_form in ('residual', 'literal')
    assert method in ('none', 'pag', 'seg', 's2'), method
    model = pipe.transformer
    original_forward, original_context = model.forward, model.cache_context
    n_dual, n_single = len(model.transformer_blocks), len(model.single_transformer_blocks)
    all_blocks = list(model.transformer_blocks) + list(model.single_transformer_blocks)
    total = len(all_blocks)
    targets = parse_blocks(blocks, n_dual, n_single) if method in ('pag', 'seg') else []
    candidates = list(range(int(s2_start), total)) if method == 's2' else []
    if method == 's2':
        assert 0 < int(s2_k) <= len(candidates)
    state = {'method': method, 'scale': float(scale), 'seg_sigma': float(seg_sigma), 'context': None,
             'conditional_calls': 0, 'unconditional_calls': 0, 'perturbed_calls': 0, 'steps_seen': [],
             'text_len': None, 'n_gen': None, 'grid': None, 'block_mode': None, 'prefix': 0, 'drop': (),
             'cache': {}, 'residual_ratio': {}, 'drop_log': [], 'gen': None, 'replayed_blocks': 0,
             'targets': targets, 'prefix_reuse': bool(prefix_reuse)}

    def set_seed(seed):
        g = torch.Generator(device='cpu')
        g.manual_seed(int(seed))
        state['gen'] = g
        state['drop_log'] = []
    state['set_seed'] = set_seed

    # Processors for pag / seg on the target blocks.
    attn_targets, originals, replacements = [], [], []
    for gi in targets:
        attn = all_blocks[gi].attn
        attn_targets.append(attn)
        originals.append(attn.processor)
        replacements.append(G24DualProcessor(attn.processor, state) if gi < n_dual
                            else G24SingleProcessor(attn.processor, state))

    # Block wrappers: record / replay of the shared prefix, identity for dropped blocks.
    block_originals = []
    for gi, blk in enumerate(all_blocks):
        orig = blk.forward
        block_originals.append((blk, orig))

        def fwd(*args, _gi=gi, _orig=orig, _dual=gi < n_dual, **kwargs):
            mode = state['block_mode']
            if mode == 'record' and _gi < state['prefix']:
                out = _orig(*args, **kwargs)
                state['cache'][_gi] = out
                return out
            if mode == 'replay':
                if _gi < state['prefix']:
                    state['replayed_blocks'] += 1
                    return state['cache'][_gi]
                if _gi in state['drop']:
                    assert not args, 'blocks are called with keyword arguments'
                    if _dual:
                        return kwargs['encoder_hidden_states'], kwargs['hidden_states']
                    return kwargs['hidden_states']
            return _orig(*args, **kwargs)
        blk.forward = fwd

    def active(step):
        return (method != 'none' and float(scale) != 0.0 and step >= start_step
                and (end_step is None or step < end_step))

    @contextmanager
    def cache_context(name):
        previous = state['context']
        state['context'] = name
        try:
            with original_context(name):
                yield
        finally:
            state['context'] = previous

    def forward(*args, **kwargs):
        ctx = state['context']
        if ctx == 'uncond':
            state['unconditional_calls'] += 1
        if ctx != 'cond':
            return original_forward(*args, **kwargs)
        state['conditional_calls'] += 1
        index = pipe.scheduler.step_index
        step = 0 if index is None else int(index)
        state['steps_seen'].append(step)
        if not active(step):
            return original_forward(*args, **kwargs)
        assert kwargs.get('return_dict') is False and not args
        nt = kwargs['encoder_hidden_states'].shape[1]
        ids = kwargs['img_ids']
        ids = ids[0] if ids.ndim == 3 else ids
        t0 = ids[0, 0]
        ng = int((ids[:, 0] == t0).sum())
        assert bool((ids[:ng, 0] == t0).all()), 'generated tokens must come first'
        h, w = int(ids[:ng, 1].max()) + 1, int(ids[:ng, 2].max()) + 1
        ar = torch.arange(ng, device=ids.device)
        assert h * w == ng and bool((ids[:ng, 1] == ar // w).all()) and bool((ids[:ng, 2] == ar % w).all()), \
            'generated tokens must be a row-major grid'
        state.update(text_len=nt, n_gen=ng, grid=(h, w))
        if method == 's2':
            perm = torch.randperm(len(candidates), generator=state['gen'])[:int(s2_k)]
            drop = tuple(sorted(candidates[int(p)] for p in perm))
            state['drop_log'].append(drop)
            prefix = min(drop)
        else:
            drop = ()
            prefix = min(targets)
        if not state['prefix_reuse']:
            prefix = 0
        state.update(block_mode='record', prefix=prefix, cache={}, drop=())
        try:
            clean = original_forward(*args, **kwargs)
        finally:
            state['block_mode'] = None
        try:
            for attn, proc in zip(attn_targets, replacements):
                attn.set_processor(proc)
            state.update(block_mode='replay', drop=drop)
            with original_context('g24'):
                perturbed = original_forward(*args, **kwargs)
            state['perturbed_calls'] += 1
        finally:
            for attn, proc in zip(attn_targets, originals):
                attn.set_processor(proc)
            state.update(block_mode=None, drop=(), cache={}, prefix=0)
        c, p = clean[0], perturbed[0]
        r = c - p
        rg, cg = r[:, :ng].float().flatten(1), c[:, :ng].float().flatten(1)
        ratio = (rg.norm(dim=1) / cg.norm(dim=1).clamp_min(1e-6)).mean()
        acc = state['residual_ratio'].setdefault(step, [0.0, 0])
        acc[0] += float(ratio)
        acc[1] += 1
        cfg_on = pipe.do_classifier_free_guidance
        assert (pipe.guidance_scale > 1) == cfg_on
        coef = float(scale) / pipe.guidance_scale if cfg_on else float(scale)
        if method == 's2' and s2_form == 'literal':
            return (c - coef * p,) + tuple(clean[1:])
        return (c + coef * r,) + tuple(clean[1:])

    def uninstall():
        for blk, orig in block_originals:
            if 'forward' in blk.__dict__:
                del blk.forward
        model.cache_context, model.forward = original_context, original_forward
        for attn, proc in zip(attn_targets, originals):
            attn.set_processor(proc)
    state['uninstall'] = uninstall

    model.cache_context, model.forward = cache_context, forward
    print(f'G24_INSTALLED method={method} scale={scale} blocks={blocks} -> global {targets} '
          f'(n_dual={n_dual}, n_single={n_single}) seg_sigma={seg_sigma} s2_k={s2_k} s2_candidates='
          f'[{s2_start},{total}) steps=[{start_step},{end_step}) prefix_reuse={prefix_reuse}', flush=True)
    return state
