"""Prompt-scoped FLUX.2 SFG for text-to-image and single-reference editing."""
from contextlib import contextmanager
import math
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_flux2 import (
    Flux2AttnProcessor, Flux2ParallelSelfAttnProcessor, _get_qkv_projections,
    apply_rotary_emb, dispatch_attention_fn,
)


def spatial_dc(x):
    """Project image values onto the radial band [0, 1) cycles/image."""
    b, n, h, d = x.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError("The frequency diagnostic requires a square image grid")
    g = x.float().reshape(b, side, side, h * d)
    f = torch.fft.fftfreq(side, d=1.0 / side, device=x.device)
    mask = (torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) < 1).float()
    spectrum = torch.fft.fft2(g, dim=(1, 2)) * mask[None, :, :, None]
    return torch.fft.ifft2(spectrum, dim=(1, 2)).real.reshape_as(x).to(x.dtype)


def bridge_attention(query, key, value, text_len, u_s, u_x, mask=None,
                     backend=None, parallel_config=None, text_rows=None, image_cols=None, dc_only=False):
    """Preserve the original all-key softmax normalizer; scale cross-value messages.

    u_s scales image-query/text-value by 1-u_s;
    u_x scales text-query/image-value by 1-u_x.
    Tensors are B, sequence, heads, head_dim (FLUX2 convention).
    text_rows (B, text_len) in {0, 1}, optional: restrict the scaling to these text positions
    (u_x: text-query rows; u_s: text-value columns). None = all text positions (original).
    """
    def attention(q, v, m):
        return dispatch_attention_fn(q, key, v, attn_mask=m,
                                     backend=backend, parallel_config=parallel_config)
    out = attention(query, value, mask)
    if u_s == 0 and u_x == 0:
        return out
    out = out.clone()
    n = query.shape[1]
    for qs, qe, vs, ve, delta in ((text_len, n, 0, text_len, -u_s),
                                 (0, text_len, text_len, n, -u_x)):
        if delta == 0:
            continue
        source = torch.zeros_like(value)
        source[:, vs:ve] = spatial_dc(value[:, vs:ve]) if dc_only and vs == text_len else value[:, vs:ve]
        if image_cols is not None and vs == text_len:  # [edit] u_x: only the selected image values (generated / reference)
            source[:, vs:ve] *= image_cols[:, :, None, None].to(source.dtype)
        if text_rows is not None and vs == 0:  # u_s: only the selected text values
            source[:, vs:ve] *= text_rows[:, :, None, None].to(source.dtype)
        m = mask if mask is None or mask.shape[-2] == 1 else mask[..., qs:qe, :]
        message = attention(query[:, qs:qe], source, m)
        if text_rows is not None and qs == 0:  # u_x: only the selected text-query rows
            message = message * text_rows[:, :, None, None].to(message.dtype)
        out[:, qs:qe] += delta * message
    return out


class Flux2SFGProcessor(Flux2AttnProcessor):
    def __init__(self, original, u_s, u_x):
        super().__init__()
        self.u_s, self.u_x = u_s, u_x
        self.text_rows = None
        self.image_cols = None  # [edit]
        self.dc_only = False
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None):
        assert encoder_hidden_states is not None, 'SFG is dual-stream only'
        q, k, v, tq, tk, tv = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        q, k, v, tq, tk, tv = [x.unflatten(-1, (-1, attn.head_dim))
                              for x in (q, k, v, tq, tk, tv)]
        q, k = attn.norm_q(q), attn.norm_k(k)
        tq, tk = attn.norm_added_q(tq), attn.norm_added_k(tk)
        q, k, v = [torch.cat(pair, dim=1) for pair in ((tq, q), (tk, k), (tv, v))]
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        nt = encoder_hidden_states.shape[1]
        out = bridge_attention(q, k, v, nt, self.u_s, self.u_x, attention_mask,
                               self._attention_backend, self._parallel_config, self.text_rows, self.image_cols,
                               self.dc_only)
        out = out.flatten(2, 3).to(q.dtype)
        text, image = out.split_with_sizes([nt, out.shape[1]-nt], dim=1)
        return attn.to_out[1](attn.to_out[0](image)), attn.to_add_out(text)


class Flux2SFGSingleProcessor(Flux2ParallelSelfAttnProcessor):
    """Flux2ParallelSelfAttnProcessor with the same bridge scaling.

    Single-stream blocks see the concatenated [text, image] sequence (text first);
    the text length of the current forward is read from the shared install state.
    """
    def __init__(self, original, u_s, u_x, state):
        super().__init__()
        self.u_s, self.u_x, self.state = u_s, u_x, state
        self.text_rows = None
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
        out = bridge_attention(query, key, value, self.state['text_len'], self.u_s, self.u_x,
                               attention_mask, self._attention_backend, self._parallel_config, self.text_rows)
        out = out.flatten(2, 3).to(query.dtype)
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        return attn.to_out(torch.cat([out, mlp_hidden_states], dim=-1))


def flat_residual_ops(residual, reference, tau=999.0, orthogonal=False, eps=1e-6):
    """Per-sample norm clip (vs reference) or projection orthogonal to reference."""
    r, ref = residual.float().flatten(1), reference.float().flatten(1)
    if orthogonal:
        coeff = (r * ref).sum(dim=1) / ref.pow(2).sum(dim=1).clamp_min(eps)
        r = r - coeff[:, None] * ref
    if float(tau) < 999.0:
        scale = torch.minimum(torch.ones_like(r[:, 0]), float(tau) * ref.norm(dim=1) / r.norm(dim=1).clamp_min(eps))
        r = r * scale[:, None]
    return r.reshape_as(residual).to(residual.dtype)


def lowpass_tokens(r, factor):
    """Low-pass (B, H*W, C) image tokens on their square row-major grid."""
    b, n, c = r.shape
    side = math.isqrt(n)
    assert side * side == n and side % factor == 0, (n, factor)
    g = r.float().reshape(b, side, side, c).permute(0, 3, 1, 2)
    low = F.interpolate(F.avg_pool2d(g, factor), size=(side, side), mode='bilinear', align_corners=False)
    return low.permute(0, 2, 3, 1).reshape(b, n, c).to(r.dtype)


def prompt_token_mask(pipe, prompt, max_sequence_length=512, part='content'):
    """Real-token mask (B, L) exactly as Flux2KleinPipeline._get_qwen3_prompt_embeds tokenizes the prompt.

    part 'content': every real token (chat template + prompt); 'prompt': real tokens overlapping the prompt's characters
    in the templated text; 'template': real tokens that do not (same tokenization, read via the offset mapping).
    """
    rows = []
    for single in ([prompt] if isinstance(prompt, str) else prompt):
        text = pipe.tokenizer.apply_chat_template([{'role': 'user', 'content': single}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        if part == 'content':
            rows.append(pipe.tokenizer(text, return_tensors='pt', padding='max_length', truncation=True,
                                       max_length=max_sequence_length)['attention_mask'][0].bool())
            continue
        enc = pipe.tokenizer(text, return_tensors='pt', padding='max_length', truncation=True,
                             max_length=max_sequence_length, return_offsets_mapping=True)
        head = '<|im_start|>user\n'
        start = text.index(head) + len(head)
        assert text[start:start + len(single)] == single, (text, single)
        off, real = enc['offset_mapping'][0], enc['attention_mask'][0].bool()
        inside = real & (off[:, 0] < start + len(single)) & (off[:, 1] > start)
        rows.append(inside if part == 'prompt' else real & ~inside)
    return torch.stack(rows)


def install_sfg(pipe, u_s=0.35, u_x=-0.45, omega=7.5, dual_layers=None, single_layers=(),
                start_step=0, end_step=None, normclip_tau=999.0, residual='raw', lowpass=0, text_scope='all',
                phases=None, image_source='all', dc_only=False):
    """Keep native true CFG and scheduler; add omega*(conditional-perturbed).

    Returning t + omega/cfg*(t-p) on the conditional call makes native CFG
    compute u + cfg*(t-u) + omega*(t-p). Unconditional calls stay untouched.
    Cache contexts identify calls, avoiding counters and seed/batch assumptions.
    The denoising step of a call is the scheduler's step index (None before the
    first scheduler.step of an image, i.e. step 0).
    """
    model = pipe.transformer
    original_forward, original_context = model.forward, model.cache_context
    dual = range(len(model.transformer_blocks)) if dual_layers is None else dual_layers
    assert residual in ('raw', 'orthogonal') and (residual == 'raw' or float(normclip_tau) >= 999.0)
    assert int(lowpass) >= 0 and (int(lowpass) == 0 or residual == 'raw')
    assert text_scope in ('all', 'content', 'pad', 'prompt', 'template'), text_scope
    assert image_source in ('all', 'gen', 'ref'), image_source  # [edit] which image values feed the u_x message
    if phases is not None:
        phases = [dict(ph) for ph in phases]
        for ph in phases:
            assert set(ph) <= {'start', 'end', 'u_x', 'u_s', 'omega'} and {'start', 'u_x', 'omega'} <= set(ph), ph
            ph.setdefault('u_s', 0.0)
            ph.setdefault('end', None)
        ends = [10**9 if ph['end'] is None else int(ph['end']) for ph in phases]
        assert all(int(ph['start']) < e for ph, e in zip(phases, ends)), phases
        assert all(e <= int(nxt['start']) for e, nxt in zip(ends, phases[1:])), 'phases must be sorted, non-overlapping'

    def active(step):
        """(u_s, u_x, omega) of this denoising step, or None for plain CFG (no perturbed pass)."""
        if phases is None:
            if omega == 0 or step < start_step or (end_step is not None and step >= end_step):
                return None
            return u_s, u_x, omega
        for ph in phases:
            if int(ph['start']) <= step and (ph['end'] is None or step < int(ph['end'])):
                return (ph['u_s'], ph['u_x'], ph['omega']) if ph['omega'] != 0 else None
        return None
    state = {'context': None, 'conditional_calls': 0, 'perturbed_calls': 0, 'text_len': None,
             'steps_seen': [], 'pending': None, 'orthogonal_applied': 0, 'unconditional_calls': 0,
             # diagnostic only (round 5): per denoising step, sum and count of ||cond - perturbed|| / ||cond||
             'residual_ratio': {}}
    if text_scope != 'all':
        # The pipeline encodes the positive prompt, then the (empty) negative prompt, through
        # self.encode_prompt; keep the token mask of the latest non-empty prompt for the conditional call.
        state.update(text_mask=None, scoped_rows=0, scoped_total=0)
        original_encode = pipe.encode_prompt

        def encode_prompt(prompt=None, *args, **kwargs):
            if prompt not in (None, '', ['']) and kwargs.get('prompt_embeds') is None:
                state['text_mask'] = prompt_token_mask(pipe, prompt, kwargs.get('max_sequence_length', 512),
                                                       'content' if text_scope == 'pad' else text_scope)
            return original_encode(prompt, *args, **kwargs)
        pipe.encode_prompt = encode_prompt
    targets = [model.transformer_blocks[i].attn for i in dual]
    if dc_only and (single_layers or image_source != 'all'):
        raise ValueError("DC diagnostic is for the dual-stream text-to-image path")
    targets += [model.single_transformer_blocks[i].attn for i in single_layers]
    originals = [attn.processor for attn in targets]
    replacements = [Flux2SFGProcessor(p, u_s, u_x) for p in originals[:len(dual)]]
    replacements += [Flux2SFGSingleProcessor(p, u_s, u_x, state) for p in originals[len(dual):]]
    assert len(set(map(id, targets))) == len(targets), 'Duplicate SFG layers'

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
        clean = original_forward(*args, **kwargs)
        if state['context'] == 'uncond':
            state['unconditional_calls'] += 1
        if state['context'] == 'uncond' and state['pending'] is not None:
            # Orthogonal residual: uncond' = uncond + omega*r_perp/(1-cfg) makes the native
            # combination uncond' + cfg*(cond-uncond') = uncond + cfg*(cond-uncond) + omega*r_perp.
            cond, r, om = state['pending']
            state['pending'] = None
            r = flat_residual_ops(r, cond - clean[0], orthogonal=True)
            state['orthogonal_applied'] += 1
            return (clean[0] + (om / (1 - pipe.guidance_scale)) * r,) + clean[1:]
        if state['context'] != 'cond':
            return clean
        assert state['pending'] is None, 'Orthogonal residual was not consumed'
        state['conditional_calls'] += 1
        index = pipe.scheduler.step_index
        step = 0 if index is None else int(index)
        state['steps_seen'].append(step)
        act = active(step)
        if act is None:
            return clean
        us, ux, om = act
        assert kwargs.get('return_dict') is False
        cfg = pipe.do_classifier_free_guidance
        assert (pipe.guidance_scale > 1) == cfg and (cfg or residual == 'raw')
        state['text_len'] = kwargs['encoder_hidden_states'].shape[1]
        rows = None
        if text_scope != 'all':
            mask = state['text_mask']
            assert mask is not None and mask.shape == kwargs['encoder_hidden_states'].shape[:2], (
                None if mask is None else mask.shape, kwargs['encoder_hidden_states'].shape)
            mask = mask.to(kwargs['encoder_hidden_states'].device)
            rows = (~mask if text_scope == 'pad' else mask).float()
            state['scoped_rows'] += int(rows.sum())
            state['scoped_total'] += rows.numel()
        cols = None
        if image_source != 'all':  # [edit] generated tokens carry T=0 in img_ids, reference images T=10, 20, ...
            gen = kwargs['img_ids'][..., 0] == 0
            assert bool(gen.any()) and bool((~gen).any()), 'image_source needs an editing call with reference tokens'
            cols = (gen if image_source == 'gen' else ~gen).float()
            state['image_cols_selected'] = int(cols[0].sum())
        try:
            for attn, processor in zip(targets, replacements):
                processor.text_rows = rows
                if hasattr(processor, 'image_cols'):
                    processor.image_cols = cols
                    processor.dc_only = dc_only
                processor.u_s, processor.u_x = us, ux
                attn.set_processor(processor)
            # Separate namespace if a cache backend is enabled later.
            with original_context('sfg'):
                perturbed = original_forward(*args, **kwargs)
            state['perturbed_calls'] += 1
        finally:
            for attn, processor in zip(targets, originals):
                attn.set_processor(processor)
        if residual == 'orthogonal':
            state['pending'] = (clean[0], clean[0] - perturbed[0], om)
            return clean
        r = clean[0] - perturbed[0]
        ratio = (r.float().flatten(1).norm(dim=1) / clean[0].float().flatten(1).norm(dim=1).clamp_min(1e-6)).mean()
        acc = state['residual_ratio'].setdefault(step, [0.0, 0])
        acc[0] += float(ratio)
        acc[1] += 1
        if int(lowpass):
            r = lowpass_tokens(r, int(lowpass))
        if float(normclip_tau) < 999.0:
            r = flat_residual_ops(r, clean[0], tau=normclip_tau)
        # With CFG the native combination u + cfg*(c' - u) then yields + omega*r; without CFG
        # c' is the final prediction: cond + omega*(cond - perturbed).
        return (clean[0] + (om / pipe.guidance_scale if cfg else om) * r,) + clean[1:]

    model.cache_context, model.forward = cache_context, forward
    print(f'SFG_INSTALLED dual_blocks={list(dual)} single_blocks={list(single_layers)} '
          f'uS={u_s} uX={u_x} omega={omega} steps=[{start_step},{end_step}) '
          f'normclip_tau={normclip_tau} residual={residual} lowpass={lowpass} text_scope={text_scope} '
          f'phases={phases} image_source={image_source}', flush=True)
    return state
