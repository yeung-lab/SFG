#!/usr/bin/env python3
"""Generate a deterministic HunyuanVideo-1.5 T2V manifest.

Two torchrun layouts are supported:

``sequence``
    All ranks cooperate on the same prompt with sequence parallelism.  Rank
    zero writes the video and progress metadata.

``data``
    Sequence parallelism is disabled.  Every rank owns one GPU, loads one
    complete pipeline, and generates the manifest rows whose global index is
    congruent to that rank modulo world size.  Sampling then has no cross-GPU
    attention communication; ranks synchronize only around setup/finalization.

Extension (prompt-only T2V): a copy of the frozen
``hunyuan_video_generate_manifest.py`` (sha 20358c49...) using
``hunyuan_video_rbg_ext``.  It accepts the frozen CLI unchanged plus

``--rbg-text-scope {all,prompt}``
    ``all`` (default) is the frozen bridge scaling over every text token;
    ``prompt`` scales the bridges of the user-prompt tokens only.

and it allows BG/RBG together with CFG (``--guidance-scale > 1``):
``D = D_uncond + g * (D_cond - D_uncond) + omega * (D_cond - D_pert)`` where
``D_pert`` is the conditional branch with the bridge perturbation; on the
first ``--bridge-active-steps`` steps each step costs 3 branch evaluations
(packed uncond/cond + perturbed cond), afterwards 2.  With the new options
off (scope ``all``, ``--guidance-scale 1`` for SFG) sampling is the frozen one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(
    Path(__file__).resolve().parents[1]
).resolve()
HUNYUAN_ROOT = REPO_ROOT / "third_party" / "HunyuanVideo-1.5"
sys.path.insert(0, str(HUNYUAN_ROOT))

import einops
import imageio
import torch
import torch.distributed as dist

from hyvideo.commons import maybe_fallback_attn_mode
from hyvideo.commons.parallel_states import initialize_parallel_state
from hyvideo.pipelines.hunyuan_video_pipeline import HunyuanVideo_1_5_Pipeline

import hunyuan_video_rbg_ext
from hunyuan_video_rbg_ext import (
    TEXT_SCOPES,
    install_hunyuan_explicit_rbg,
    prompt_token_mask,
    rbg_runtime_stats,
)

FROZEN_GENERATOR_SHA256 = "20358c49f108624a610065feccf5ae46afc0ab46c11472535a1bdfe28561c9db"
FROZEN_RBG_SHA256 = "b607c3eb9328cf993ded067b361cec8ae76ef1beb1dbd5c5d380b9261d398b4c"


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("prompt", "seed", "relative_output"):
                if key not in row:
                    raise ValueError(f"{path}:{line_number}: missing {key!r}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_video(video: torch.Tensor, path: Path, fps: int) -> None:
    if video.ndim == 5:
        if video.shape[0] != 1:
            raise ValueError(f"Expected batch size one, got {tuple(video.shape)}")
        video = video[0]
    frames = (video * 255).clamp(0, 255).to(torch.uint8)
    frames = einops.rearrange(frames, "c f h w -> f h w c").cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps)


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def broadcast_bool(value: bool) -> bool:
    if not dist.is_initialized():
        return value
    payload = [value if rank() == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return bool(payload[0])


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temp.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True))
        handle.write("\n")
        handle.flush()


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    temp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paired HunyuanVideo-1.5 T2V videos from a JSONL manifest"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=REPO_ROOT / "models" / "HunyuanVideo-1.5",
    )
    parser.add_argument("--method", required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--flow-shift", type=float, default=5.0)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--video-length", type=int, default=121)
    parser.add_argument("--aspect-ratio", default="16:9")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--parallel-mode",
        choices=("sequence", "data"),
        default="sequence",
        help=(
            "sequence: all torchrun ranks cooperate on each video; "
            "data: one independent single-GPU pipeline per rank"
        ),
    )
    parser.add_argument(
        "--bg-bridge-drop-u",
        type=float,
        default=0.0,
        help=(
            "Enable explicit BG with positive u on the image-query <- text-value "
            "bridge. For example, 0.1 constructs a 0.9x bridge branch."
        ),
    )
    parser.add_argument(
        "--rbg-bridge-drop-u",
        type=float,
        default=0.0,
        help=(
            "Enable SD3.5-style explicit RBG with negative u. "
            "For example, -0.1 constructs a 1.1x text-query <- image-value branch."
        ),
    )
    parser.add_argument(
        "--rbg-omega",
        type=float,
        default=1.0,
        help="Multiplier in D_clean + omega * (D_clean - D_bg_rbg)",
    )
    parser.add_argument(
        "--rbg-layers",
        default="all",
        help="Comma-separated zero-based double-block indices, or all",
    )
    parser.add_argument(
        "--bridge-active-steps",
        "--rbg-active-steps",
        dest="bridge_active_steps",
        type=int,
        default=0,
        help=(
            "Apply the BG/RBG counterfactual only on the first N denoising "
            "steps; 0 applies it on every step."
        ),
    )
    parser.add_argument(
        "--rbg-text-scope",
        choices=TEXT_SCOPES,
        default="all",
        help=(
            "Text tokens whose bridges the BG/RBG counterfactual scales: all "
            "(frozen behaviour) or prompt (user-prompt tokens of the LLM stream "
            "only; template, byT5, vision slots and padding untouched)."
        ),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offloading", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.guidance_scale < 1:
        raise ValueError("guidance scale must be >= 1; use 1 for no-CFG")
    rbg_enabled = (
        args.bg_bridge_drop_u != 0.0 or args.rbg_bridge_drop_u != 0.0
    )
    bridge_active_steps = (
        (args.bridge_active_steps or args.num_inference_steps) if rbg_enabled else 0
    )
    cfg_plus_sfg = rbg_enabled and args.guidance_scale > 1.0
    if args.rbg_text_scope != "all" and not rbg_enabled:
        raise ValueError("--rbg-text-scope prompt requires a non-zero bridge u")
    if rbg_enabled:
        if not 0.0 <= args.bg_bridge_drop_u <= 1.0:
            raise ValueError("BG requires --bg-bridge-drop-u in [0, 1]")
        if not -2.0 <= args.rbg_bridge_drop_u <= 0.0:
            raise ValueError("RBG requires --rbg-bridge-drop-u in [-2, 0]")
        if args.rbg_omega < 0.0:
            raise ValueError("--rbg-omega must be >= 0")
        if not 1 <= bridge_active_steps <= args.num_inference_steps:
            raise ValueError(
                "--bridge-active-steps must be in [1, num_inference_steps]"
            )
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    sequence_parallel_size = world_size if args.parallel_mode == "sequence" else 1
    initialize_parallel_state(sp=sequence_parallel_size)

    rows = iter_jsonl(args.manifest.resolve())
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]
    indexed_rows = list(enumerate(rows))
    if args.parallel_mode == "data":
        owned_rows = [item for item in indexed_rows if item[0] % world_size == rank()]
    else:
        owned_rows = indexed_rows

    output_dir = args.output_dir.resolve()
    progress_path = (
        output_dir / f"generation_progress.rank{rank():02d}.jsonl"
        if args.parallel_mode == "data"
        else output_dir / "generation_progress.jsonl"
    )
    try:
        flash_attn_version = importlib.metadata.version("flash-attn")
    except importlib.metadata.PackageNotFoundError:
        flash_attn_version = None
    run_config = {
        "schema_version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "method": args.method,
        "guidance_scale": args.guidance_scale,
        "cfg_enabled": args.guidance_scale > 1,
        "bridge_guidance_enabled": rbg_enabled,
        "rbg_enabled": rbg_enabled,
        "rbg_mode": "explicit" if rbg_enabled else "none",
        "rbg_direction": (
            "both"
            if args.bg_bridge_drop_u and args.rbg_bridge_drop_u
            else "image_to_text"
            if args.bg_bridge_drop_u
            else "text_to_image"
            if args.rbg_bridge_drop_u
            else None
        ),
        "bg_bridge_drop_u": args.bg_bridge_drop_u if rbg_enabled else None,
        "bg_bridge_multiplier": (
            1.0 - args.bg_bridge_drop_u if rbg_enabled else None
        ),
        "rbg_bridge_drop_u": args.rbg_bridge_drop_u if rbg_enabled else None,
        "rbg_strong_bridge_multiplier": (
            1.0 - args.rbg_bridge_drop_u if rbg_enabled else None
        ),
        "rbg_omega": args.rbg_omega if rbg_enabled else None,
        "rbg_layers": args.rbg_layers if rbg_enabled else None,
        "bridge_active_steps": bridge_active_steps if rbg_enabled else None,
        "bridge_active_fraction": (
            bridge_active_steps / args.num_inference_steps if rbg_enabled else None
        ),
        "rbg_branch_mode": (
            ("sequential_conditional_half" if cfg_plus_sfg else "sequential")
            if rbg_enabled
            else None
        ),
        "rbg_formula": (
            (
                "D_uncond + g * (D_cond - D_uncond) + omega * (D_cond - D_pert)"
                if cfg_plus_sfg
                else "D_clean + omega * (D_clean - D_bg_rbg)"
            )
            if rbg_enabled
            else None
        ),
        "rbg_text_scope": args.rbg_text_scope if rbg_enabled else None,
        "sfg_mode": (
            ("cfg_plus_sfg" if cfg_plus_sfg else "sfg_only") if rbg_enabled else None
        ),
        "cfg_plus_sfg": cfg_plus_sfg,
        "sfg_perturbed_branch": "conditional_only" if rbg_enabled else None,
        "cfg_active_steps": args.num_inference_steps if args.guidance_scale > 1 else 0,
        "branch_evaluations_per_step": {
            "bridge_active": (2 if args.guidance_scale > 1 else 1) + (1 if rbg_enabled else 0),
            "after_bridge_window": 2 if args.guidance_scale > 1 else 1,
        },
        "generator_ext": True,
        "generator_script": str(Path(__file__).resolve()),
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "rbg_module": str(Path(hunyuan_video_rbg_ext.__file__).resolve()),
        "rbg_module_sha256": sha256_file(Path(hunyuan_video_rbg_ext.__file__).resolve()),
        "frozen_generator_base_sha256": FROZEN_GENERATOR_SHA256,
        "frozen_rbg_base_sha256": FROZEN_RBG_SHA256,
        "flow_shift": args.flow_shift,
        "num_inference_steps": args.num_inference_steps,
        "video_length": args.video_length,
        "aspect_ratio": args.aspect_ratio,
        "fps": args.fps,
        "prompt_rewrite": False,
        "super_resolution": False,
        "vae_tile_parallelism": args.parallel_mode == "sequence",
        "cache": False,
        "dtype": "bfloat16",
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "flash_attn_version": flash_attn_version,
        "attention_mode_effective": maybe_fallback_attn_mode("flash"),
        "transformer_version": "480p_t2v",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest.resolve()),
        "model_path": str(args.model_path.resolve()),
        "hunyuan_source_commit": "60783e704160023913bee78f0b47036d393d4dfa",
        "reference_transformer_sha256": "71f9affa1115fef2b14bd41fba30eab966fe80c9ed98e0fcba495dbc6d8fff86",
        "world_size": world_size,
        "parallel_mode": args.parallel_mode,
        "sequence_parallel_size": sequence_parallel_size,
        "data_parallel_size": world_size if args.parallel_mode == "data" else 1,
        "requested_video_count": len(rows),
    }
    if rank() == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "generation_config.json", run_config)
    if dist.is_initialized():
        dist.barrier()

    device = torch.device("cpu" if args.offloading else "cuda")
    transformer_init_device = device
    pipeline = HunyuanVideo_1_5_Pipeline.create_pipeline(
        pretrained_model_name_or_path=str(args.model_path.resolve()),
        transformer_version="480p_t2v",
        create_sr_pipeline=False,
        transformer_dtype=torch.bfloat16,
        device=device,
        transformer_init_device=transformer_init_device,
    )
    pipeline.apply_infer_optimization(
        infer_state=None,
        enable_offloading=args.offloading,
        enable_group_offloading=args.offloading,
        overlap_group_offloading=False,
    )

    # Count logical denoising-step invocations independently of RBG's internal
    # branch forwards.  With guidance_scale=1 and RBG disabled this must be
    # exactly one transformer evaluation per sampling step.
    transformer_step_invocations = 0

    def count_transformer_step(_module, _inputs):
        nonlocal transformer_step_invocations
        transformer_step_invocations += 1

    nfe_hook = pipeline.transformer.register_forward_pre_hook(count_transformer_step)
    if rbg_enabled:
        controller = install_hunyuan_explicit_rbg(
            pipeline.transformer,
            bg_bridge_drop_u=args.bg_bridge_drop_u,
            bridge_drop_u=args.rbg_bridge_drop_u,
            omega=args.rbg_omega,
            layers=args.rbg_layers,
            total_steps=args.num_inference_steps,
            active_steps=bridge_active_steps,
            text_scope=args.rbg_text_scope,
            cfg_scale=args.guidance_scale,
        )
        if rank() == 0:
            print(
                "RBG installed: "
                + json.dumps(controller.config.to_dict(), sort_keys=True),
                flush=True,
            )
    prompt_scope = rbg_enabled and args.rbg_text_scope == "prompt"

    completed = 0
    skipped = 0
    writes_outputs = args.parallel_mode == "data" or rank() == 0
    for local_index, (index, row) in enumerate(owned_rows):
        output_path = output_dir / row["relative_output"]
        should_skip = False
        if writes_outputs:
            should_skip = (
                args.resume and output_path.is_file() and output_path.stat().st_size > 0
            )
        if args.parallel_mode == "sequence":
            should_skip = broadcast_bool(should_skip)
        if should_skip:
            skipped += 1
            if writes_outputs:
                print(f"[{index + 1}/{len(rows)}] skip {output_path}", flush=True)
            continue

        started = time.monotonic()
        if writes_outputs:
            rank_prefix = f"rank={rank()} " if args.parallel_mode == "data" else ""
            print(
                f"[{index + 1}/{len(rows)}] {rank_prefix}method={args.method} "
                f"cfg={args.guidance_scale:g} seed={row['seed']} "
                f"output={output_path}",
                flush=True,
            )

        prompt_info = None
        if prompt_scope:
            prompt_rows, valid_rows, prompt_info = prompt_token_mask(
                pipeline.text_encoder, str(row["prompt"]), pipeline.text_len
            )
            controller.set_prompt_token_mask(prompt_rows, valid_rows)
            if writes_outputs:
                print(
                    "prompt scope: "
                    + json.dumps(
                        {
                            key: prompt_info[key]
                            for key in (
                                "crop_start",
                                "llm_valid_token_count",
                                "prompt_token_count",
                                "suffix_token_count",
                                "suffix_tokens",
                            )
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

        result = pipeline(
            enable_sr=False,
            prompt=str(row["prompt"]),
            aspect_ratio=args.aspect_ratio,
            num_inference_steps=args.num_inference_steps,
            video_length=args.video_length,
            guidance_scale=args.guidance_scale,
            flow_shift=args.flow_shift,
            negative_prompt="",
            seed=int(row["seed"]),
            output_type="pt",
            prompt_rewrite=False,
            return_pre_sr_video=False,
            enable_vae_tile_parallelism=args.parallel_mode == "sequence",
        )
        if prompt_scope:
            controller.clear_prompt_token_mask()

        if writes_outputs:
            save_video(result.videos, output_path, args.fps)
            elapsed = time.monotonic() - started
            record = {
                "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "index": index,
                "method": args.method,
                "prompt": row["prompt"],
                "seed": row["seed"],
                "relative_output": row["relative_output"],
                "bytes": output_path.stat().st_size,
                "elapsed_seconds": elapsed,
            }
            if prompt_info is not None:
                record["prompt_token_count"] = prompt_info["prompt_token_count"]
                record["llm_valid_token_count"] = prompt_info["llm_valid_token_count"]
            append_jsonl(progress_path, record)
            print(f"saved {output_path} ({elapsed:.1f}s)", flush=True)
        completed += 1
        del result
        if dist.is_initialized() and args.parallel_mode == "sequence":
            dist.barrier()

    nfe_hook.remove()
    expected_step_invocations = completed * args.num_inference_steps
    if transformer_step_invocations != expected_step_invocations:
        raise RuntimeError(
            "unexpected transformer invocation count: "
            f"actual={transformer_step_invocations} "
            f"expected={expected_step_invocations}"
        )

    runtime_rbg = rbg_runtime_stats(pipeline.transformer)
    if runtime_rbg is not None:
        expected_strong_forward_calls = completed * bridge_active_steps
        if int(runtime_rbg["logical_forward_calls"]) != expected_step_invocations:
            raise RuntimeError(
                "BG/RBG logical forward schedule mismatch: "
                f"actual={runtime_rbg['logical_forward_calls']} "
                f"expected={expected_step_invocations}"
            )
        if int(runtime_rbg["strong_forward_calls"]) != expected_strong_forward_calls:
            raise RuntimeError(
                "BG/RBG active-step count mismatch: "
                f"actual={runtime_rbg['strong_forward_calls']} "
                f"expected={expected_strong_forward_calls}"
            )
        actual_calls = int(runtime_rbg["bridge_attention_calls"])
        expected_calls = int(runtime_rbg["expected_bridge_attention_calls"])
        if actual_calls != expected_calls:
            raise RuntimeError(
                f"BG/RBG did not cover every selected block: actual={actual_calls} "
                f"expected={expected_calls}"
            )
        for label in ("bg", "rbg"):
            actual_direction_calls = int(runtime_rbg[f"{label}_attention_calls"])
            expected_direction_calls = int(
                runtime_rbg[f"expected_{label}_attention_calls"]
            )
            if actual_direction_calls != expected_direction_calls:
                raise RuntimeError(
                    f"{label.upper()} directional bridge call mismatch: "
                    f"actual={actual_direction_calls} "
                    f"expected={expected_direction_calls}"
                )
        if int(runtime_rbg["strong_forward_calls"]) > 0:
            residual_ratio = runtime_rbg["first_residual_relative_rms"]
            if residual_ratio is None or float(residual_ratio) <= 0.0:
                raise RuntimeError(f"RBG counterfactual residual is not active: {residual_ratio}")
        # Extension audits: CFG packing, conditional-only perturbation, prompt scope.
        expected_cfg_clean = expected_step_invocations if args.guidance_scale > 1 else 0
        expected_cfg_strong = expected_strong_forward_calls if args.guidance_scale > 1 else 0
        extension_checks = {
            "cfg_clean_forward_calls": (int(runtime_rbg["cfg_clean_forward_calls"]), expected_cfg_clean),
            "single_clean_forward_calls": (
                int(runtime_rbg["single_clean_forward_calls"]),
                expected_step_invocations - expected_cfg_clean,
            ),
            "cfg_strong_forward_calls": (int(runtime_rbg["cfg_strong_forward_calls"]), expected_cfg_strong),
            "uncond_perturbed_forward_calls": (int(runtime_rbg["uncond_perturbed_forward_calls"]), 0),
            "max_strong_batch": (
                int(runtime_rbg["max_strong_batch"]),
                1 if int(runtime_rbg["strong_forward_calls"]) > 0 else 0,
            ),
        }
        if prompt_scope:
            extension_checks.update(
                prompt_mask_videos=(int(runtime_rbg["prompt_mask_videos"]), completed),
                scoped_strong_forward_calls=(
                    int(runtime_rbg["scoped_strong_forward_calls"]),
                    expected_strong_forward_calls,
                ),
                text_mask_checks=(int(runtime_rbg["text_mask_checks"]), expected_strong_forward_calls),
            )
        for label, (actual_value, expected_value) in extension_checks.items():
            if actual_value != expected_value:
                raise RuntimeError(
                    f"extension audit {label}: actual={actual_value} expected={expected_value}"
                )

    if runtime_rbg is not None:
        # A packed CFG call costs two sample-equivalent evaluations; the
        # perturbed branch is always one (conditional) sample.
        branch_model_evaluations = (
            2 * int(runtime_rbg["cfg_clean_forward_calls"])
            + int(runtime_rbg["single_clean_forward_calls"])
            + int(runtime_rbg["strong_forward_calls"])
        )
        expected_branch_model_evaluations = (
            expected_step_invocations * (2 if args.guidance_scale > 1 else 1)
            + completed * bridge_active_steps
        )
    else:
        # CFG packs conditional/unconditional branches in one batched module
        # invocation but still costs two sample-equivalent model evaluations.
        branch_multiplier = 2 if args.guidance_scale > 1 else 1
        branch_model_evaluations = transformer_step_invocations * branch_multiplier
        expected_branch_model_evaluations = expected_step_invocations * branch_multiplier
    if branch_model_evaluations != expected_branch_model_evaluations:
        raise RuntimeError(
            "unexpected branch-model evaluation count: "
            f"actual={branch_model_evaluations} "
            f"expected={expected_branch_model_evaluations}"
        )
    nfe_runtime = {
        "transformer_step_invocations": transformer_step_invocations,
        "expected_transformer_step_invocations": expected_step_invocations,
        "branch_model_evaluations": branch_model_evaluations,
        "expected_branch_model_evaluations": expected_branch_model_evaluations,
        "generated_video_count": completed,
        "sampling_steps_per_video": args.num_inference_steps,
        "bridge_active_steps_per_video": bridge_active_steps if rbg_enabled else 0,
        "nfe_per_step": (
            branch_model_evaluations / expected_step_invocations
            if expected_step_invocations
            else None
        ),
        "rbg_enabled": rbg_enabled,
        "cfg_enabled": args.guidance_scale > 1,
        "cfg_plus_sfg": cfg_plus_sfg,
    }
    if not rbg_enabled and args.guidance_scale == 1.0 and completed:
        if nfe_runtime["nfe_per_step"] != 1.0:
            raise RuntimeError(
                f"NoGuidance must use exactly 1 NFE/step: {nfe_runtime}"
            )

    local_summary = {
        "rank": rank(),
        "generated_this_run": completed,
        "skipped_existing": skipped,
        "rbg_runtime": runtime_rbg,
        "nfe_runtime": nfe_runtime,
    }
    if args.parallel_mode == "data" and dist.is_initialized():
        rank_summaries: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(rank_summaries, local_summary)
    else:
        rank_summaries = [local_summary]

    if rank() == 0:
        bad_outputs = [
            row["relative_output"]
            for row in rows
            if not (output_dir / row["relative_output"]).is_file()
            or (output_dir / row["relative_output"]).stat().st_size <= 0
        ]
        if bad_outputs:
            raise RuntimeError(
                f"generation incomplete; invalid outputs include {bad_outputs[:5]}"
            )

        if args.parallel_mode == "data":
            progress_by_index: dict[int, dict[str, Any]] = {}
            for worker_rank in range(world_size):
                shard_path = output_dir / f"generation_progress.rank{worker_rank:02d}.jsonl"
                if not shard_path.is_file():
                    continue
                for line in shard_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    progress_by_index[int(record["index"])] = record
            for index, row in indexed_rows:
                if index not in progress_by_index:
                    output_path = output_dir / row["relative_output"]
                    progress_by_index[index] = {
                        "completed_at_utc": None,
                        "elapsed_seconds": None,
                        "index": index,
                        "method": args.method,
                        "prompt": row["prompt"],
                        "seed": row["seed"],
                        "relative_output": row["relative_output"],
                        "bytes": output_path.stat().st_size,
                        "recovered_from_existing_output": True,
                    }
            write_jsonl(
                output_dir / "generation_progress.jsonl",
                [progress_by_index[index] for index, _row in indexed_rows],
            )

        if rbg_enabled and args.parallel_mode == "data":
            per_rank_runtime = [
                {
                    "rank": int(summary["rank"]),
                    **summary["rbg_runtime"],
                }
                for summary in rank_summaries
                if summary is not None and summary["rbg_runtime"] is not None
            ]
            residuals = [
                float(item["first_residual_relative_rms"])
                for item in per_rank_runtime
                if item.get("first_residual_relative_rms") is not None
            ]
            runtime_rbg = {
                **per_rank_runtime[0],
                "logical_forward_calls": sum(
                    int(item["logical_forward_calls"]) for item in per_rank_runtime
                ),
                "clean_forward_calls": sum(
                    int(item["clean_forward_calls"]) for item in per_rank_runtime
                ),
                "strong_forward_calls": sum(
                    int(item["strong_forward_calls"]) for item in per_rank_runtime
                ),
                "bridge_attention_calls": sum(
                    int(item["bridge_attention_calls"]) for item in per_rank_runtime
                ),
                "expected_bridge_attention_calls": sum(
                    int(item["expected_bridge_attention_calls"])
                    for item in per_rank_runtime
                ),
                "bg_attention_calls": sum(
                    int(item["bg_attention_calls"]) for item in per_rank_runtime
                ),
                "expected_bg_attention_calls": sum(
                    int(item["expected_bg_attention_calls"])
                    for item in per_rank_runtime
                ),
                "rbg_attention_calls": sum(
                    int(item["rbg_attention_calls"]) for item in per_rank_runtime
                ),
                "expected_rbg_attention_calls": sum(
                    int(item["expected_rbg_attention_calls"])
                    for item in per_rank_runtime
                ),
                "first_residual_relative_rms": min(residuals) if residuals else None,
                "first_residual_relative_rms_max": max(residuals) if residuals else None,
                **{
                    key: sum(int(item[key]) for item in per_rank_runtime)
                    for key in (
                        "cfg_clean_forward_calls",
                        "single_clean_forward_calls",
                        "cfg_strong_forward_calls",
                        "uncond_perturbed_forward_calls",
                        "prompt_mask_videos",
                        "scoped_strong_forward_calls",
                        "scoped_text_rows_sum",
                        "valid_text_rows_sum",
                        "text_mask_checks",
                    )
                },
                "max_strong_batch": max(int(item["max_strong_batch"]) for item in per_rank_runtime),
                "rank_count": len(per_rank_runtime),
                "per_rank": per_rank_runtime,
            }

        generated_total = sum(
            int(summary["generated_this_run"])
            for summary in rank_summaries
            if summary is not None
        )
        skipped_total = sum(
            int(summary["skipped_existing"])
            for summary in rank_summaries
            if summary is not None
        )
        per_rank_nfe = [
            {"rank": int(summary["rank"]), **summary["nfe_runtime"]}
            for summary in rank_summaries
            if summary is not None
        ]
        total_step_invocations = sum(
            int(item["transformer_step_invocations"]) for item in per_rank_nfe
        )
        total_expected_step_invocations = sum(
            int(item["expected_transformer_step_invocations"])
            for item in per_rank_nfe
        )
        total_branch_evaluations = sum(
            int(item["branch_model_evaluations"]) for item in per_rank_nfe
        )
        total_expected_branch_evaluations = sum(
            int(item["expected_branch_model_evaluations"])
            for item in per_rank_nfe
        )
        nfe_runtime = {
            "transformer_step_invocations": total_step_invocations,
            "expected_transformer_step_invocations": total_expected_step_invocations,
            "branch_model_evaluations": total_branch_evaluations,
            "expected_branch_model_evaluations": total_expected_branch_evaluations,
            "generated_video_count": generated_total,
            "sampling_steps_per_video": args.num_inference_steps,
            "bridge_active_steps_per_video": (
                bridge_active_steps if rbg_enabled else 0
            ),
            "nfe_per_step": (
                total_branch_evaluations / total_expected_step_invocations
                if total_expected_step_invocations
                else None
            ),
            "rbg_enabled": rbg_enabled,
            "cfg_enabled": args.guidance_scale > 1,
            "cfg_plus_sfg": cfg_plus_sfg,
            "rank_count": len(per_rank_nfe),
            "per_rank": per_rank_nfe,
        }
        prompt_scope_summary = None
        if prompt_scope and args.parallel_mode == "data":
            counts = [
                int(record["prompt_token_count"])
                for record in progress_by_index.values()
                if record.get("prompt_token_count") is not None
            ]
            prompt_scope_summary = {
                "videos_with_prompt_token_count": len(counts),
                "prompt_tokens_min": min(counts) if counts else None,
                "prompt_tokens_max": max(counts) if counts else None,
                "prompt_tokens_mean": sum(counts) / len(counts) if counts else None,
                "perturbed_forwards": runtime_rbg["scoped_strong_forward_calls"],
                "perturbed_text_rows_sum": runtime_rbg["scoped_text_rows_sum"],
                "valid_text_rows_sum": runtime_rbg["valid_text_rows_sum"],
                "note": (
                    "rows = user-prompt tokens of the LLM stream that the bridge scaling touches, "
                    "per perturbed forward; valid = unmasked text positions of that forward"
                ),
            }
        write_json(
            output_dir / "generation_complete.json",
            {
                **run_config,
                "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "generated_this_run": generated_total,
                "skipped_existing": skipped_total,
                "rbg_runtime": runtime_rbg,
                "nfe_runtime": nfe_runtime,
                "prompt_scope_summary": prompt_scope_summary,
            },
        )
        print(
            f"COMPLETE method={args.method} generated={generated_total} "
            f"skipped={skipped_total}",
            flush=True,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
