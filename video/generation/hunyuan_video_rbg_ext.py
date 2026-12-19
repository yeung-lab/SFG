#!/usr/bin/env python3
"""Explicit directional Bridge Guidance for HunyuanVideo-1.5.

This is the HunyuanVideo analogue of the explicit SD3/SD3.5 BG/RBG path in
``latent_sd35.py``.  A combined counterfactual can weaken the useful
image-query <- text-value bridge (BG) while strengthening the adverse
text-query <- image-value bridge (RBG):

    D_guided = D_clean + omega * (D_clean - D_bg_rbg)

``D_bg_rbg`` uses the same latent, timestep, and prompt as ``D_clean``.  Under
the project convention, BG ``u=+0.1`` gives a 0.9x image<-text bridge and RBG
``u=-0.1`` gives a 1.1x text<-image bridge.  The two model evaluations are
executed sequentially to retain the same counterfactual as SD3.5 without
doubling peak activation memory.  A first-N-step schedule can restrict this
extra branch to the early denoising trajectory.

The upstream HunyuanVideo source is not edited.  Installation wraps one loaded
transformer instance and temporarily replaces the module-level
``parallel_attention`` call used by its double-stream blocks.

Extensions (prompt-only T2V; this file is a copy of the frozen
``hunyuan_video_rbg.py`` sha b607c3eb...; with ``text_scope='all'`` and
``cfg_scale=1`` every tensor operation is the frozen one):

``text_scope='prompt'``
    The bridge scaling touches only the user-prompt tokens of the LLM
    (Qwen2.5-VL) text stream.  BG (uS, image-query <- text-value) uses only
    the values of prompt tokens; RBG (uX, text-query <- image-value) adds its
    contribution only on prompt-token query rows.  Template/suffix tokens,
    byT5 glyph tokens, the (masked) vision slots and padding are untouched.
    Full attention is kept (the softmax normalizer is never changed).  The
    prompt tokens are located with the tokenizer's offset mapping on the
    exact chat-templated text that the pipeline encodes
    (``prompt_token_mask``), then mapped through the transformer's own
    ``reorder_txt_token`` layout (byT5 then vision reordering).

``cfg_scale > 1`` (CFG + SFG)
    The pipeline packs [uncond, cond] in one batched call.  The clean batched
    call is left exactly as in CFG; the perturbed branch is evaluated on the
    conditional half only (batch 1, the unconditional branch is never
    perturbed) and the conditional output is replaced by
    ``cond + (omega / g) * (cond - pert)`` so that the pipeline's native
    combination gives
    ``D_uncond + g * (D_cond - D_uncond) + omega * (D_cond - D_pert)``.
    On a step where the pipeline makes a single conditional call (no CFG, or
    after its CFG window) the frozen formula ``D + omega * (D - D_pert)`` is
    used.
"""

from __future__ import annotations

import importlib
import types
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from hyvideo.commons.parallel_states import get_parallel_state
from hyvideo.utils.communications import all_gather, all_to_all_4D

TEXT_SCOPES = ("all", "prompt")
USER_TURN_MARKER = "<|im_start|>user\n"
# Names of the transformer forward inputs whose dim 0 is the CFG batch.
_BATCHED_POSITIONAL = 5  # hidden_states, timestep, text_states, text_states_2, encoder_attention_mask
_BATCHED_KWARGS = (
    "hidden_states",
    "timestep",
    "text_states",
    "text_states_2",
    "encoder_attention_mask",
    "timestep_r",
    "vision_states",
    "guidance",
)


@dataclass(frozen=True)
class ExplicitRBGConfig:
    """Frozen runtime definition of the SD3.5-style BG/RBG intervention."""

    bg_bridge_drop_u: float = 0.0
    bridge_drop_u: float = -0.1
    omega: float = 1.0
    layer_indices: tuple[int, ...] = ()
    direction: str = "text_to_image"
    branch_mode: str = "sequential"
    total_steps: int = 1
    active_steps: int = 1
    normclip_tau: float = 999.0
    orthogonal: bool = False
    text_scope: str = "all"
    cfg_scale: float = 1.0

    @property
    def bg_bridge_delta(self) -> float:
        return -float(self.bg_bridge_drop_u)

    @property
    def rbg_bridge_delta(self) -> float:
        return -float(self.bridge_drop_u)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bg_bridge_delta"] = self.bg_bridge_delta
        payload["bg_bridge_multiplier"] = 1.0 + self.bg_bridge_delta
        payload["rbg_bridge_delta"] = self.rbg_bridge_delta
        payload["rbg_bridge_multiplier"] = 1.0 + self.rbg_bridge_delta
        # Backward-compatible names for historical RBG-only audits.
        payload["strong_bridge_delta"] = self.rbg_bridge_delta
        payload["strong_bridge_multiplier"] = 1.0 + self.rbg_bridge_delta
        payload["active_fraction"] = self.active_steps / self.total_steps
        payload["cfg_plus_sfg"] = self.cfg_scale > 1.0
        payload["formula"] = (
            "D_uncond + g * (D_cond - D_uncond) + omega * (D_cond - D_pert)"
            if self.cfg_scale > 1.0
            else "D_clean + omega * (D_clean - D_bg_rbg)"
        )
        return payload


def prompt_token_mask(text_encoder, prompt: str, text_len: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """User-prompt token mask on the cropped LLM sequence that the pipeline encodes.

    Re-tokenizes the exact chat-templated text of ``TextEncoder.text2tokens``
    (``data_type='video'``) with offsets, checks that the ids and attention
    mask are identical to ``text2tokens``, selects the real tokens whose
    character span overlaps the user prompt inside the templated text, and
    crops at the encoder's ``crop_start`` like ``TextEncoder.encode``.

    Returns ``(prompt_rows, valid_rows, info)``: two bool tensors of shape
    ``(1, text_len)`` (prompt tokens; all real tokens = the attention mask the
    transformer receives for this prompt) and a small dict for logs/tests.
    """

    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt-only scope needs a non-empty string prompt")
    tokenizer = text_encoder.tokenizer
    template = text_encoder.prompt_template_video
    crop_start = int(template.get("crop_start", -1))
    if crop_start <= 0:
        raise RuntimeError(f"video template crop_start was not computed: {crop_start}")
    conversation = text_encoder.apply_text_to_template(prompt, template["template"])
    if not isinstance(conversation, list):
        raise TypeError("expected the chat-list video template")
    text = tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    max_length = int(text_len) + crop_start
    ours = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    reference = text_encoder.text2tokens(prompt, data_type="video", max_length=int(text_len))
    if not torch.equal(ours["input_ids"].cpu(), reference["input_ids"].cpu()):
        raise RuntimeError("offset tokenization differs from TextEncoder.text2tokens input_ids")
    if not torch.equal(ours["attention_mask"].cpu(), reference["attention_mask"].cpu()):
        raise RuntimeError("offset tokenization differs from TextEncoder.text2tokens attention_mask")

    start = text.index(USER_TURN_MARKER) + len(USER_TURN_MARKER)
    end = start + len(prompt)
    if text[start:end] != prompt or not text[end:].startswith("<|im_end|>"):
        raise RuntimeError("user prompt is not verbatim in the templated text")
    ids = ours["input_ids"][0]
    offsets = ours["offset_mapping"][0]
    real = ours["attention_mask"][0].bool()
    inside = real & (offsets[:, 0] < end) & (offsets[:, 1] > start)
    selected = inside.nonzero(as_tuple=False)[:, 0]
    if selected.numel() == 0:
        raise RuntimeError(f"no prompt tokens found for {prompt!r}")
    first, last = int(selected[0]), int(selected[-1])
    if selected.numel() != last - first + 1:
        raise RuntimeError("prompt tokens are not contiguous")
    if int(offsets[first, 0]) < start or int(offsets[last, 1]) > end:
        raise RuntimeError("a selected token straddles the prompt boundary")
    if first != crop_start:
        raise RuntimeError(
            f"first prompt token {first} is not at crop_start {crop_start}; the crop would cut or keep template tokens"
        )
    decoded = tokenizer.decode(ids[selected].tolist())
    if decoded != prompt:
        raise RuntimeError(f"decoded prompt tokens {decoded!r} != prompt {prompt!r}")
    prompt_rows = inside[crop_start:].clone()[None]
    valid_rows = real[crop_start:].clone()[None]
    if prompt_rows.shape[1] != int(text_len):
        raise RuntimeError(f"cropped length {prompt_rows.shape[1]} != text_len {text_len}")
    suffix_ids = ids[crop_start:][valid_rows[0] & ~prompt_rows[0]]
    info = {
        "crop_start": crop_start,
        "templated_token_count": int(real.sum()),
        "llm_valid_token_count": int(valid_rows.sum()),
        "prompt_token_count": int(prompt_rows.sum()),
        "suffix_token_count": int((valid_rows & ~prompt_rows).sum()),
        "suffix_tokens": tokenizer.convert_ids_to_tokens(suffix_ids.tolist()),
        "prompt_tokens": tokenizer.convert_ids_to_tokens(ids[selected].tolist()),
        "decoded_prompt": decoded,
    }
    return prompt_rows, valid_rows, info


def _slice_batch(value: Any, batch_size: int, index: int) -> Any:
    if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == batch_size:
        return value[index : index + 1]
    return value


def _conditional_inputs(args: tuple, kwargs: dict, batch_size: int, index: int) -> tuple[tuple, dict]:
    """Inputs of the transformer call restricted to one batch element (the CFG conditional half)."""

    new_args = tuple(
        _slice_batch(item, batch_size, index) if position < _BATCHED_POSITIONAL else item
        for position, item in enumerate(args)
    )
    new_kwargs = {}
    for name, item in kwargs.items():
        if name in _BATCHED_KWARGS:
            new_kwargs[name] = _slice_batch(item, batch_size, index)
        elif name == "extra_kwargs" and isinstance(item, dict):
            new_kwargs[name] = {key: _slice_batch(val, batch_size, index) for key, val in item.items()}
        else:
            new_kwargs[name] = item
    return new_args, new_kwargs


def _forward_input(args: tuple, kwargs: dict, position: int, name: str) -> Any:
    if len(args) > position:
        return args[position]
    return kwargs.get(name)


def _normalize_layers(layers: str | Iterable[int], depth: int) -> tuple[int, ...]:
    if depth < 1:
        raise ValueError("RBG requires at least one double-stream block")
    if isinstance(layers, str):
        value = layers.strip().lower()
        if value in {"", "all"}:
            selected = tuple(range(depth))
        else:
            try:
                selected = tuple(int(item.strip()) for item in value.split(",") if item.strip())
            except ValueError as exc:
                raise ValueError(f"invalid RBG layer list: {layers!r}") from exc
    else:
        selected = tuple(int(item) for item in layers)
    selected = tuple(sorted(set(selected)))
    if not selected:
        raise ValueError("RBG layer selection is empty")
    invalid = [index for index in selected if index < 0 or index >= depth]
    if invalid:
        raise ValueError(f"RBG layer indices outside [0, {depth - 1}]: {invalid}")
    return selected


def _torch_value_slice_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_mask: torch.Tensor,
    key_mask: torch.Tensor,
) -> torch.Tensor:
    """SDPA fallback for the contribution of a value slice.

    Tensors use Hunyuan's ``[batch, sequence, heads, head_dim]`` layout.
    ``value`` already contains zeros outside the selected source slice.
    """

    attended = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=key_mask[:, None, None, :],
        dropout_p=0.0,
        is_causal=False,
    )
    attended = attended * query_mask[:, None, :, None].to(attended.dtype)
    return attended.transpose(1, 2).contiguous()


def _flash_value_slice_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_mask: torch.Tensor,
    key_mask: torch.Tensor,
) -> torch.Tensor:
    """FlashAttention varlen evaluation with separate query and KV masks."""

    from einops import rearrange
    from flash_attn import flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input, unpad_input

    batch_size, query_len, heads, _head_dim = query.shape
    query_flat, query_indices, cu_query, max_query, _ = unpad_input(
        rearrange(query, "b s h d -> b s (h d)"), query_mask
    )
    key_flat, _key_indices, cu_key, max_key, _ = unpad_input(
        rearrange(key, "b s h d -> b s (h d)"), key_mask
    )
    value_flat, _value_indices, _cu_value, _max_value, _ = unpad_input(
        rearrange(value, "b s h d -> b s (h d)"), key_mask
    )
    query_unpad = rearrange(query_flat, "n (h d) -> n h d", h=heads)
    key_unpad = rearrange(key_flat, "n (h d) -> n h d", h=heads)
    value_unpad = rearrange(value_flat, "n (h d) -> n h d", h=heads)
    output_unpad = flash_attn_varlen_func(
        query_unpad,
        key_unpad,
        value_unpad,
        cu_query,
        cu_key,
        max_query,
        max_key,
        0.0,
        softmax_scale=None,
        causal=False,
    )
    return rearrange(
        pad_input(
            rearrange(output_unpad, "n h d -> n (h d)"),
            query_indices,
            batch_size,
            query_len,
        ),
        "b s (h d) -> b s h d",
        h=heads,
    )


def _value_slice_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_mask: torch.Tensor,
    key_mask: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    if query.is_cuda and query.dtype in {torch.float16, torch.bfloat16}:
        return (
            _flash_value_slice_attention(query, key, value, query_mask, key_mask),
            "flash_attn_varlen",
        )
    return _torch_value_slice_attention(query, key, value, query_mask, key_mask), "torch_sdpa"


class HunyuanExplicitRBG:
    """Controller installed on one HunyuanVideo-1.5 transformer instance."""

    def __init__(
        self,
        transformer: torch.nn.Module,
        *,
        bg_bridge_drop_u: float,
        bridge_drop_u: float,
        omega: float,
        layers: str | Iterable[int],
        total_steps: int,
        active_steps: int,
        text_scope: str = "all",
        cfg_scale: float = 1.0,
    ) -> None:
        bg_bridge_drop_u = float(bg_bridge_drop_u)
        bridge_drop_u = float(bridge_drop_u)
        omega = float(omega)
        total_steps = int(total_steps)
        active_steps = int(active_steps)
        cfg_scale = float(cfg_scale)
        if text_scope not in TEXT_SCOPES:
            raise ValueError(f"text_scope must be one of {TEXT_SCOPES}, got {text_scope!r}")
        if cfg_scale < 1.0:
            raise ValueError("cfg_scale must be >= 1 (1 = SFG without CFG)")
        if not 0.0 <= bg_bridge_drop_u <= 1.0:
            raise ValueError(
                "explicit BG requires bg_bridge_drop_u in [0, 1]; "
                "positive u weakens the image-query <- text-value counterfactual"
            )
        if not -2.0 <= bridge_drop_u <= 0.0:
            raise ValueError(
                "explicit RBG requires bridge_drop_u in [-2, 0]; "
                "negative u strengthens the text-query <- image-value counterfactual"
            )
        if bg_bridge_drop_u == 0.0 and bridge_drop_u == 0.0:
            raise ValueError("explicit BG/RBG requires at least one non-zero bridge u")
        if omega < 0.0:
            raise ValueError("explicit BG/RBG omega must be >= 0")
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        if not 1 <= active_steps <= total_steps:
            raise ValueError("active_steps must be in [1, total_steps]")

        double_blocks = getattr(transformer, "double_blocks", None)
        single_blocks = getattr(transformer, "single_blocks", None)
        if double_blocks is None or single_blocks is None:
            raise TypeError("expected a HunyuanVideo transformer with double_blocks/single_blocks")
        if len(single_blocks) != 0:
            raise ValueError(
                "this Hunyuan RBG path is intentionally pinned to the all-double-stream "
                f"HunyuanVideo-1.5 checkpoint; found {len(single_blocks)} single blocks"
            )
        selected = _normalize_layers(layers, len(double_blocks))
        if bg_bridge_drop_u and bridge_drop_u:
            direction = "both"
        elif bg_bridge_drop_u:
            direction = "image_to_text"
        else:
            direction = "text_to_image"
        self.config = ExplicitRBGConfig(
            bg_bridge_drop_u=bg_bridge_drop_u,
            bridge_drop_u=bridge_drop_u,
            omega=omega,
            layer_indices=selected,
            direction=direction,
            total_steps=total_steps,
            active_steps=active_steps,
            text_scope=text_scope,
            cfg_scale=cfg_scale,
        )
        self.transformer = transformer
        self.selected_layers = frozenset(selected)
        self.strong_branch_active = False
        self.clean_forward_calls = 0
        self.strong_forward_calls = 0
        self.logical_forward_calls = 0
        self.bridge_attention_calls = 0
        self.bg_attention_calls = 0
        self.rbg_attention_calls = 0
        self.bridge_backend: str | None = None
        self.first_residual_relative_rms: float | None = None
        # Extension state.
        self.cfg_clean_forward_calls = 0  # clean calls carrying the packed [uncond, cond] batch
        self.single_clean_forward_calls = 0  # clean calls with one (conditional) branch
        self.cfg_strong_forward_calls = 0  # perturbed calls made on a CFG step (cond half only)
        self.max_strong_batch = 0
        self.uncond_perturbed_forward_calls = 0  # perturbed calls fed the unconditional half (must stay 0)
        self.prompt_rows: torch.Tensor | None = None  # (1, L_llm) bool, set per video
        self.valid_rows: torch.Tensor | None = None  # (1, L_llm) bool, set per video
        self.prompt_mask_videos = 0
        self.active_text_rows: torch.Tensor | None = None  # (1, L_txt) in the block layout
        self.expected_text_mask: torch.Tensor | None = None
        self.text_mask_checked = False
        self.text_mask_checks = 0
        self.scoped_strong_forward_calls = 0
        self.scoped_text_rows_sum = 0  # prompt rows per perturbed forward, summed
        self.valid_text_rows_sum = 0  # unmasked text rows per perturbed forward, summed
        self.text_len_last: int | None = None
        self.scoped_text_rows_last: int | None = None

        transformer_module = importlib.import_module(
            "hyvideo.models.transformers.hunyuanvideo_1_5_transformer"
        )
        existing = getattr(transformer_module, "_cfgpp_explicit_rbg_controller", None)
        if existing is not None:
            raise RuntimeError("Hunyuan explicit RBG is already installed in this process")
        self.transformer_module = transformer_module
        self.original_parallel_attention = transformer_module.parallel_attention
        self.original_forward = transformer.forward

    def _bridge_contribution(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        k: tuple[torch.Tensor, torch.Tensor],
        v: tuple[torch.Tensor, torch.Tensor],
        text_mask: torch.Tensor | None,
        *,
        direction: str,
        text_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bridge message under full attention weights.

        ``text_rows`` (``(B, text_len)`` bool, optional) restricts the bridge
        to those text positions: the text-value columns for ``image_to_text``
        and the text-query rows for ``text_to_image``.  ``None`` is the frozen
        all-text behaviour.
        """
        image_query, text_query = q
        image_key, text_key = k
        image_value, text_value = v
        parallel_dims = get_parallel_state()
        sp_enabled = parallel_dims.sp_enabled

        if sp_enabled:
            sp_group = parallel_dims.sp_group
            sp_size = parallel_dims.sp
            sp_rank = parallel_dims.sp_rank
            image_query = all_to_all_4D(
                image_query, sp_group, scatter_dim=2, gather_dim=1
            )
            image_key = all_to_all_4D(
                image_key, sp_group, scatter_dim=2, gather_dim=1
            )
            image_value = all_to_all_4D(
                image_value, sp_group, scatter_dim=2, gather_dim=1
            )

            def local_heads(tensor: torch.Tensor) -> torch.Tensor:
                head_count = tensor.shape[2]
                if head_count % sp_size != 0:
                    raise ValueError(
                        f"text attention heads {head_count} are not divisible by SP size {sp_size}"
                    )
                width = head_count // sp_size
                return tensor.narrow(2, sp_rank * width, width)

            text_query = local_heads(text_query)
            text_key = local_heads(text_key)
            text_value = local_heads(text_value)

        batch_size, text_len = text_query.shape[:2]
        if text_mask is None:
            text_mask_bool = torch.ones(
                (batch_size, text_len), device=text_query.device, dtype=torch.bool
            )
        else:
            if tuple(text_mask.shape) != (batch_size, text_len):
                raise ValueError(
                    f"unexpected text mask {tuple(text_mask.shape)} for text Q {tuple(text_query.shape)}"
                )
            text_mask_bool = text_mask.to(device=text_query.device, dtype=torch.bool)
        if text_rows is not None:
            if tuple(text_rows.shape) != (batch_size, text_len):
                raise ValueError(
                    f"unexpected text rows {tuple(text_rows.shape)} for text Q {tuple(text_query.shape)}"
                )
            text_rows = text_rows.to(device=text_query.device, dtype=torch.bool)

        key_all = torch.cat((image_key, text_key), dim=1)
        image_mask = torch.ones(
            (batch_size, image_key.shape[1]), device=text_query.device, dtype=torch.bool
        )
        key_mask = torch.cat((image_mask, text_mask_bool), dim=1)
        if direction == "text_to_image":
            # Full attention weights, but only image values, isolate
            # A_text<-image V_image for text-query targets.
            target_query = text_query
            target_mask = text_mask_bool
            target_len = text_len
            source_value = torch.cat(
                (image_value, torch.zeros_like(text_value)), dim=1
            )
        elif direction == "image_to_text":
            # Full attention weights, but only text values, isolate
            # A_image<-text V_text for image-query targets.
            target_query = image_query
            target_mask = image_mask
            target_len = image_query.shape[1]
            if text_rows is not None:
                # Prompt scope: only the values of the selected text tokens.
                text_value = text_value * text_rows[:, :, None, None].to(text_value.dtype)
            source_value = torch.cat(
                (torch.zeros_like(image_value), text_value), dim=1
            )
        else:
            raise ValueError(f"unsupported bridge direction: {direction}")
        contribution, backend = _value_slice_attention(
            target_query,
            key_all,
            source_value,
            target_mask,
            key_mask,
        )
        self.bridge_backend = backend
        if sp_enabled:
            contribution = all_gather(contribution, dim=2, group=parallel_dims.sp_group).contiguous()
        if text_rows is not None and direction == "text_to_image":
            # Prompt scope: the message is added only on the selected text-query rows.
            contribution = contribution * text_rows[:, :, None, None].to(contribution.dtype)
        return contribution.reshape(batch_size, target_len, -1)

    def parallel_attention(self, q, k, v, img_q_len, img_kv_len, **kwargs):
        attended = self.original_parallel_attention(
            q,
            k,
            v,
            img_q_len,
            img_kv_len,
            **kwargs,
        )
        block_idx = kwargs.get("block_idx")
        if not self.strong_branch_active or block_idx not in self.selected_layers:
            return attended

        text_rows = None
        if self.config.text_scope == "prompt":
            text_rows = self.active_text_rows
            if text_rows is None:
                raise RuntimeError("prompt scope: no text rows for this perturbed forward")
            if not self.text_mask_checked:
                # Once per perturbed forward: the layout replicated from the
                # transformer inputs must be the text mask the blocks receive.
                block_mask = kwargs.get("text_mask")
                if block_mask is None or tuple(block_mask.shape) != tuple(text_rows.shape):
                    raise RuntimeError(
                        f"prompt scope: block text mask {None if block_mask is None else tuple(block_mask.shape)} "
                        f"vs rows {tuple(text_rows.shape)}"
                    )
                if not torch.equal(block_mask.bool(), self.expected_text_mask):
                    raise RuntimeError("prompt scope: replicated text layout differs from the block text mask")
                if bool((text_rows & ~block_mask.bool()).any()):
                    raise RuntimeError("prompt scope: selected rows include masked text positions")
                if int(q[1].shape[1]) != int(text_rows.shape[1]):
                    raise RuntimeError("prompt scope: text Q length differs from the rows")
                self.text_mask_checked = True
                self.text_mask_checks += 1

        if self.config.bg_bridge_delta:
            contribution = self._bridge_contribution(
                q,
                k,
                v,
                kwargs.get("text_mask"),
                direction="image_to_text",
                text_rows=text_rows,
            )
            image_output = attended[:, : int(img_q_len)]
            if image_output.shape != contribution.shape:
                raise RuntimeError(
                    "BG bridge contribution/output mismatch: "
                    f"output={tuple(image_output.shape)} "
                    f"contribution={tuple(contribution.shape)}"
                )
            image_output.add_(contribution, alpha=self.config.bg_bridge_delta)
            self.bg_attention_calls += 1
        if self.config.rbg_bridge_delta:
            contribution = self._bridge_contribution(
                q,
                k,
                v,
                kwargs.get("text_mask"),
                direction="text_to_image",
                text_rows=text_rows,
            )
            text_output = attended[:, int(img_q_len) :]
            if text_output.shape != contribution.shape:
                raise RuntimeError(
                    "RBG bridge contribution/output mismatch: "
                    f"output={tuple(text_output.shape)} "
                    f"contribution={tuple(contribution.shape)}"
                )
            text_output.add_(contribution, alpha=self.config.rbg_bridge_delta)
            self.rbg_attention_calls += 1
        self.bridge_attention_calls += 1
        return attended

    def set_prompt_token_mask(self, prompt_rows: torch.Tensor, valid_rows: torch.Tensor) -> None:
        """Prompt / real-token masks ``(1, L_llm)`` of the next video's positive prompt."""

        if self.config.text_scope != "prompt":
            raise RuntimeError("set_prompt_token_mask requires text_scope='prompt'")
        if prompt_rows.shape != valid_rows.shape or prompt_rows.ndim != 2 or prompt_rows.shape[0] != 1:
            raise ValueError(f"bad prompt masks {tuple(prompt_rows.shape)} {tuple(valid_rows.shape)}")
        prompt_rows = prompt_rows.bool()
        valid_rows = valid_rows.bool()
        if bool((prompt_rows & ~valid_rows).any()) or not bool(prompt_rows.any()):
            raise ValueError("prompt rows must be a non-empty subset of the real tokens")
        self.prompt_rows = prompt_rows
        self.valid_rows = valid_rows
        self.prompt_mask_videos += 1

    def clear_prompt_token_mask(self) -> None:
        self.prompt_rows = None
        self.valid_rows = None

    def _prepare_text_rows(self, args: tuple, kwargs: dict, batch_size: int) -> None:
        """Map the LLM prompt mask into the double-block text layout of this call.

        Mirrors ``HunyuanVideo_1_5_DiffusionTransformer.forward``: byT5 tokens
        are reordered in front of the LLM tokens (valid byT5, valid LLM, byT5
        pad, LLM pad), then the vision slots are reordered in the same way.
        The replicated mask is checked against the block text mask once per
        perturbed forward in ``parallel_attention``.
        """

        if batch_size != 1:
            raise RuntimeError(f"prompt scope perturbs one conditional sample; got batch {batch_size}")
        if self.prompt_rows is None or self.valid_rows is None:
            raise RuntimeError("prompt scope: set_prompt_token_mask was not called for this video")
        transformer = self.transformer
        text_mask = _forward_input(args, kwargs, 4, "encoder_attention_mask")
        if text_mask is None:
            raise RuntimeError("prompt scope requires the text attention mask")
        device = text_mask.device
        prompt_rows = self.prompt_rows.to(device)
        valid_rows = self.valid_rows.to(device)
        if tuple(text_mask.shape) != tuple(valid_rows.shape) or not torch.equal(text_mask.bool(), valid_rows):
            raise RuntimeError("prompt scope: the perturbed call's text mask is not this prompt's tokenizer mask")
        flags = prompt_rows[..., None].to(torch.float32)
        mask = text_mask
        if transformer.glyph_byT5_v2:
            extra = _forward_input(args, kwargs, 15, "extra_kwargs") or {}
            byt5_mask = extra["byt5_text_mask"]
            byt5_flags = torch.zeros((batch_size, byt5_mask.shape[1], 1), device=device, dtype=torch.float32)
            flags, mask = transformer.reorder_txt_token(byt5_flags, flags, byt5_mask, mask, zero_feat=True)
        vision_states = _forward_input(args, kwargs, 6, "vision_states")
        mask_type = _forward_input(args, kwargs, 14, "mask_type") or "t2v"
        if transformer.vision_in is not None and vision_states is not None:
            vision_len = vision_states.shape[1]
            if mask_type == "t2v" and torch.all(vision_states == 0):
                extra_mask = torch.zeros((batch_size, vision_len), dtype=mask.dtype, device=device)
            else:
                extra_mask = torch.ones((batch_size, vision_len), dtype=mask.dtype, device=device)
            vision_flags = torch.zeros((batch_size, vision_len, 1), device=device, dtype=torch.float32)
            flags, mask = transformer.reorder_txt_token(vision_flags, flags, extra_mask, mask)
        rows = flags[..., 0] > 0.5
        expected_mask = mask.bool()
        rows_count = int(rows.sum())
        if rows_count != int(prompt_rows.sum()):
            raise RuntimeError(f"prompt rows lost in the layout: {rows_count} vs {int(prompt_rows.sum())}")
        self.active_text_rows = rows
        self.expected_text_mask = expected_mask
        self.scoped_strong_forward_calls += 1
        self.scoped_text_rows_sum += rows_count
        self.valid_text_rows_sum += int(expected_mask.sum())
        self.text_len_last = int(rows.shape[1])
        self.scoped_text_rows_last = rows_count

    def guided_forward(self, *args, **kwargs):
        if bool(kwargs.get("output_features", False)):
            raise ValueError("Hunyuan explicit BG/RBG does not support output_features=True")
        if kwargs.get("return_dict", False):
            raise ValueError("Hunyuan explicit BG/RBG requires return_dict=False")

        step_index = self.logical_forward_calls % self.config.total_steps
        self.logical_forward_calls += 1
        self.strong_branch_active = False
        batch_size = int(_forward_input(args, kwargs, 0, "hidden_states").shape[0])
        # The pipeline packs [uncond, cond] (in that order) on a CFG step.
        cfg_step = self.config.cfg_scale > 1.0 and batch_size == 2
        if self.config.cfg_scale > 1.0 and batch_size not in (1, 2):
            raise RuntimeError(f"CFG + SFG supports one prompt per call; got batch {batch_size}")
        clean_output = self.original_forward(*args, **kwargs)
        self.clean_forward_calls += 1
        if cfg_step:
            self.cfg_clean_forward_calls += 1
        else:
            self.single_clean_forward_calls += 1
        if step_index >= self.config.active_steps:
            return clean_output
        if cfg_step:
            # Perturb the conditional half only; the unconditional branch is
            # never perturbed and the clean packed call above is untouched.
            strong_args, strong_kwargs = _conditional_inputs(args, kwargs, batch_size, 1)
        else:
            strong_args, strong_kwargs = args, kwargs
        strong_batch = int(_forward_input(strong_args, strong_kwargs, 0, "hidden_states").shape[0])
        self.max_strong_batch = max(self.max_strong_batch, strong_batch)
        if cfg_step:
            packed_text = _forward_input(args, kwargs, 2, "text_states")
            strong_text = _forward_input(strong_args, strong_kwargs, 2, "text_states")
            if strong_text.data_ptr() != packed_text[1:2].data_ptr():
                self.uncond_perturbed_forward_calls += 1
        if self.config.text_scope == "prompt":
            self._prepare_text_rows(strong_args, strong_kwargs, strong_batch)
        try:
            self.strong_branch_active = True
            self.text_mask_checked = False
            strong_output = self.original_forward(*strong_args, **strong_kwargs)
        finally:
            self.strong_branch_active = False
            self.active_text_rows = None
            self.expected_text_mask = None
        if self.config.text_scope == "prompt" and not self.text_mask_checked:
            raise RuntimeError("prompt scope: no selected block was perturbed")
        self.strong_forward_calls += 1

        if cfg_step:
            self.cfg_strong_forward_calls += 1
            clean_packed = clean_output[0]
            uncond_prediction = clean_packed[0:1]
            clean_prediction = clean_packed[1:2]
            bridge_prediction = strong_output[0]
            if bridge_prediction.shape != clean_prediction.shape:
                raise RuntimeError(
                    f"perturbed/conditional shape mismatch: {tuple(bridge_prediction.shape)} "
                    f"vs {tuple(clean_prediction.shape)}"
                )
            residual = clean_prediction - bridge_prediction
            # cond' = cond + (omega / g) * (cond - pert), computed in fp32 and
            # rounded once; the pipeline's uncond + g * (cond' - uncond) then
            # adds omega * (cond - pert) to the CFG prediction.  omega = 0
            # returns cond exactly.
            cond32 = clean_prediction.float()
            guided_cond = (
                cond32 + (self.config.omega / self.config.cfg_scale) * (cond32 - bridge_prediction.float())
            ).to(clean_prediction.dtype)
            guided_prediction = torch.cat((uncond_prediction, guided_cond), dim=0)
        else:
            clean_prediction = clean_output[0]
            bridge_prediction = strong_output[0]
            residual = clean_prediction - bridge_prediction
            guided_prediction = clean_prediction + self.config.omega * residual

        if self.first_residual_relative_rms is None:
            residual_rms = residual.float().square().mean().sqrt()
            clean_rms = clean_prediction.float().square().mean().sqrt().clamp_min(1e-8)
            self.first_residual_relative_rms = float((residual_rms / clean_rms).item())
        return (guided_prediction, clean_output[1])

    def install(self) -> "HunyuanExplicitRBG":
        self.transformer_module.parallel_attention = self.parallel_attention
        self.transformer_module._cfgpp_explicit_rbg_controller = self

        controller = self

        def wrapped_forward(_transformer_self, *args, **kwargs):
            return controller.guided_forward(*args, **kwargs)

        self.transformer.forward = types.MethodType(wrapped_forward, self.transformer)
        self.transformer._cfgpp_explicit_rbg_controller = self
        return self

    def runtime_stats(self) -> dict[str, Any]:
        expected_per_strong_forward = len(self.config.layer_indices)
        expected_bg_calls = (
            self.strong_forward_calls * expected_per_strong_forward
            if self.config.bg_bridge_delta
            else 0
        )
        expected_rbg_calls = (
            self.strong_forward_calls * expected_per_strong_forward
            if self.config.rbg_bridge_delta
            else 0
        )
        return {
            **self.config.to_dict(),
            "logical_forward_calls": self.logical_forward_calls,
            "clean_forward_calls": self.clean_forward_calls,
            "strong_forward_calls": self.strong_forward_calls,
            "bridge_attention_calls": self.bridge_attention_calls,
            "expected_bridge_attention_calls": (
                self.strong_forward_calls * expected_per_strong_forward
            ),
            "bg_attention_calls": self.bg_attention_calls,
            "expected_bg_attention_calls": expected_bg_calls,
            "rbg_attention_calls": self.rbg_attention_calls,
            "expected_rbg_attention_calls": expected_rbg_calls,
            "bridge_backend": self.bridge_backend,
            "first_residual_relative_rms": self.first_residual_relative_rms,
            # Extension counters.
            "cfg_clean_forward_calls": self.cfg_clean_forward_calls,
            "single_clean_forward_calls": self.single_clean_forward_calls,
            "cfg_strong_forward_calls": self.cfg_strong_forward_calls,
            "uncond_perturbed_forward_calls": self.uncond_perturbed_forward_calls,
            "max_strong_batch": self.max_strong_batch,
            "prompt_mask_videos": self.prompt_mask_videos,
            "scoped_strong_forward_calls": self.scoped_strong_forward_calls,
            "scoped_text_rows_sum": self.scoped_text_rows_sum,
            "valid_text_rows_sum": self.valid_text_rows_sum,
            "text_mask_checks": self.text_mask_checks,
            "text_len_last": self.text_len_last,
            "scoped_text_rows_last": self.scoped_text_rows_last,
        }


def install_hunyuan_explicit_rbg(
    transformer: torch.nn.Module,
    *,
    bg_bridge_drop_u: float = 0.0,
    bridge_drop_u: float = -0.1,
    omega: float = 1.0,
    layers: str | Iterable[int] = "all",
    total_steps: int = 1,
    active_steps: int | None = None,
    text_scope: str = "all",
    cfg_scale: float = 1.0,
) -> HunyuanExplicitRBG:
    """Install SD3.5-style explicit BG/RBG on a loaded Hunyuan transformer."""

    if active_steps is None:
        active_steps = total_steps

    return HunyuanExplicitRBG(
        transformer,
        bg_bridge_drop_u=bg_bridge_drop_u,
        bridge_drop_u=bridge_drop_u,
        omega=omega,
        layers=layers,
        total_steps=total_steps,
        active_steps=active_steps,
        text_scope=text_scope,
        cfg_scale=cfg_scale,
    ).install()


def rbg_runtime_stats(transformer: torch.nn.Module) -> dict[str, Any] | None:
    controller = getattr(transformer, "_cfgpp_explicit_rbg_controller", None)
    return None if controller is None else controller.runtime_stats()
