"""SD3-Medium: distil the guided velocity into attention LoRA weights."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Dict, List

from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms
from diffusers import StableDiffusion3Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent / "image" / "sd3"))
from latent_sd35 import SFGJointAttnProcessor2_0
from sd3_lora_adapter import SD3LoRAAdapter

PRESET = {
    "lora_rank": 16,
    "lora_alpha": 16,
    "lora_target_regex": "transformer_blocks\\.\\d+\\.attn\\.(to_q|to_k|to_v|add_q_proj|add_k_proj|add_v_proj|to_out\\.0|to_add_out)$",
    "resolution": 1024,
    "max_train_samples": 60000,
    "max_train_steps": 6000,
    "lr_total_steps": 6000,
    "train_batch_size": 2,
    "num_workers": 4,
    "learning_rate": 0.00001,
    "lr_scheduler": "cosine",
    "lr_warmup_steps": 300,
    "lr_min_factor": 0.1,
    "base_preservation_weight": 0.25,
    "rbg_teacher_omega": 8,
    "rbg_teacher_bridge_drop_u": -0.4,
    "rbg_teacher_bridge_drop_u_t2i": -0.4,
    "rbg_teacher_direction": "text_to_image",
    "timestep_sampling": "uniform",
    "timestep_early_fraction": 1,
    "empty_prompt_prob": 0.1,
    "weight_decay": 0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-8,
    "max_grad_norm": 1,
    "seed": 42,
    "dtype": "bf16",
    "log_every": 10,
    "save_every": 1000,
    "center_crop": 1
}


def build_image_transform(resolution: int, center_crop: bool = True):
    crop = transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution)
    return transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            crop,
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


class CocoCaptionDataset(Dataset):
    def __init__(
        self,
        image_root: Path,
        annotation_file: Path,
        resolution: int,
        max_samples: int = 0,
        center_crop: bool = True,
    ):
        self.image_root = Path(image_root)
        with Path(annotation_file).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        file_by_id: Dict[int, str] = {int(item["id"]): item["file_name"] for item in data["images"]}
        samples = []
        for ann in data["annotations"]:
            image_id = int(ann["image_id"])
            file_name = file_by_id.get(image_id)
            if file_name is None:
                continue
            path = self.image_root / file_name
            if path.is_file():
                samples.append({"image": str(path), "caption": str(ann["caption"]).strip()})
        if max_samples and max_samples > 0:
            samples = samples[: int(max_samples)]
        if not samples:
            raise ValueError(f"No COCO caption samples found under {image_root}.")
        self.samples = samples

        self.transform = build_image_transform(resolution, center_crop=center_crop)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample["image"]) as image:
            image = image.convert("RGB")
            pixel_values = self.transform(image)
        return {"pixel_values": pixel_values, "caption": sample["caption"], "prompt_source": "coco"}


def collate_fn(examples):
    batch = {
        "captions": [example["caption"] for example in examples],
        "prompt_sources": [example.get("prompt_source", "unknown") for example in examples],
    }
    if all("pixel_values" in example for example in examples):
        batch["pixel_values"] = torch.stack([example["pixel_values"] for example in examples], dim=0)
    return batch


def setup_dist():
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 0, 1, device
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size, torch.device(f"cuda:{local_rank}")


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def seed_everything(seed: int, rank: int) -> None:
    seed = int(seed) + int(rank)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dtype_from_name(name: str):
    lowered = str(name).lower()
    if lowered in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if lowered in {"fp16", "float16", "half"}:
        return torch.float16
    if lowered in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def encode_prompt(pipe, captions: List[str], device: torch.device):
    prompt_embeds, _, pooled_prompt_embeds, _ = pipe.encode_prompt(
        prompt=captions,
        prompt_2=None,
        prompt_3=None,
        negative_prompt=None,
        negative_prompt_2=None,
        negative_prompt_3=None,
        do_classifier_free_guidance=False,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        pooled_prompt_embeds=None,
        negative_pooled_prompt_embeds=None,
        device=device,
        clip_skip=None,
        num_images_per_prompt=1,
        max_sequence_length=256,
        lora_scale=None,
    )
    return prompt_embeds, pooled_prompt_embeds


def capture_attn_processors(transformer):
    return [(block.attn, block.attn.processor) for block in transformer.transformer_blocks]


def restore_attn_processors(saved_processors) -> None:
    for attn, processor in saved_processors:
        if hasattr(attn, "set_processor"):
            attn.set_processor(processor)
        else:
            attn.processor = processor


def lr_factor_for_step(
    step: int,
    *,
    max_train_steps: int,
    warmup_steps: int,
    scheduler: str,
    min_factor: float,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max(1e-8, float(step) / float(warmup_steps))
    if scheduler == "cosine":
        decay_steps = max(1, int(max_train_steps) - int(warmup_steps))
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_factor) + (1.0 - float(min_factor)) * cosine
    return 1.0


def set_optimizer_lr(optimizer, base_lr: float, factor: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(base_lr) * float(factor)


def module_from_adapter(adapter):
    return adapter.module if hasattr(adapter, "module") else adapter


def adapter_forward(adapter, hidden_states, timesteps, prompt_embeds, pooled_prompt_embeds):
    return adapter(
        hidden_states=hidden_states,
        timestep=timesteps,
        encoder_hidden_states=prompt_embeds,
        pooled_projections=pooled_prompt_embeds,
        return_dict=False,
    )[0]


def sample_train_timesteps(
    scheduler,
    batch_size: int,
    device: torch.device,
    *,
    mode: str,
    early_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    timesteps = scheduler.timesteps.to(device=device)
    num_steps = int(timesteps.shape[0])
    if num_steps <= 0:
        raise RuntimeError("scheduler.timesteps is empty")
    mode = str(mode).lower()
    if mode == "uniform":
        start = 0
        end = num_steps
    elif mode in {"early", "high_noise", "high-noise"}:
        start = 0
        end = max(1, int(round(num_steps * float(early_fraction))))
    else:
        raise ValueError(f"Unsupported timestep sampling mode: {mode}")
    end = min(num_steps, max(start + 1, end))
    indices = torch.randint(start, end, (int(batch_size),), device=device)
    return timesteps[indices], indices


def distillation_loss(adapter, inputs, processors, args):
    student = module_from_adapter(adapter)
    student.set_scale(0.)
    try:
        with torch.no_grad():
            clean = adapter_forward(adapter, *inputs)
            for attn, _ in processors:
                attn.set_processor(SFGJointAttnProcessor2_0(
                    sfg_strength_u=args.rbg_teacher_bridge_drop_u,
                    sfg_strength_u_t2i=args.rbg_teacher_bridge_drop_u_t2i,
                    bridge_direction=args.rbg_teacher_direction))
            auxiliary = adapter_forward(adapter, *inputs)
            target = clean + args.rbg_teacher_omega * (clean - auxiliary)
    finally:
        restore_attn_processors(processors)
        student.set_scale(1.)
    pred = adapter_forward(adapter, *inputs).float()
    fit = (pred - target.float()).square().flatten(1).mean(1).mean()
    keep = (pred - clean.float()).square().flatten(1).mean(1).mean()
    return fit + args.base_preservation_weight * keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "image-root", "annotations", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.set_defaults(**PRESET)
    args = parser.parse_args()
    rank, local_rank, world_size, device = setup_dist()
    is_main = rank == 0
    seed_everything(args.seed, rank)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    if is_main:
        (args.output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8")

    dtype = dtype_from_name(args.dtype)
    pipe = StableDiffusion3Pipeline.from_pretrained(
        str(args.model),
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.eval()
    pipe.transformer.eval()
    for component_name in ["vae", "text_encoder", "text_encoder_2", "text_encoder_3"]:
        component = getattr(pipe, component_name, None)
        if component is not None:
            component.eval()
            for param in component.parameters():
                param.requires_grad_(False)
    for param in pipe.transformer.parameters():
        param.requires_grad_(False)
    adapter = SD3LoRAAdapter(
        pipe.transformer,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_regex=args.lora_target_regex,
    ).to(device)
    base_attn_processors = capture_attn_processors(pipe.transformer)
    if world_size > 1:
        adapter = DistributedDataParallel(adapter, device_ids=[local_rank], output_device=local_rank)

    optimizer = torch.optim.AdamW(
        [param for param in module_from_adapter(adapter).trainable_parameters() if param.requires_grad],
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    scheduler_total_steps = int(args.lr_total_steps) if int(args.lr_total_steps) > 0 else int(args.max_train_steps)
    base_lr = float(args.learning_rate)
    dataset = CocoCaptionDataset(args.image_root, args.annotations, args.resolution,
                                 args.max_train_samples, bool(args.center_crop))
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )
    if not len(dataloader):
        raise ValueError("Not enough COCO samples for one global batch")
    global_step = epoch = 0
    try:
        while global_step < args.max_train_steps:
            sampler.set_epoch(epoch)
            for batch in dataloader:
                if global_step >= args.max_train_steps:
                    break
                captions = [
                    "" if random.random() < float(args.empty_prompt_prob) else caption
                    for caption in batch["captions"]
                ]
                with torch.no_grad():
                    prompt_embeds, pooled_prompt_embeds = encode_prompt(pipe, captions, device)
                    pixel_values = batch["pixel_values"].to(device=device, dtype=dtype, non_blocking=True)
                    latents = pipe.vae.encode(pixel_values).latent_dist.sample()
                    latents = (latents - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
                    noise = torch.randn_like(latents)
                    timesteps, _ = sample_train_timesteps(
                        pipe.scheduler,
                        latents.shape[0],
                        device,
                        mode=args.timestep_sampling,
                        early_fraction=args.timestep_early_fraction,
                    )
                    noisy_latents = pipe.scheduler.scale_noise(latents, timesteps, noise)
                global_step += 1
                set_optimizer_lr(optimizer, base_lr, lr_factor_for_step(
                    global_step, max_train_steps=scheduler_total_steps, warmup_steps=args.lr_warmup_steps,
                    scheduler=args.lr_scheduler, min_factor=args.lr_min_factor))
                optimizer.zero_grad(set_to_none=True)
                inputs = noisy_latents, timesteps, prompt_embeds, pooled_prompt_embeds
                with torch.autocast(device_type=device.type, dtype=dtype):
                    loss = distillation_loss(adapter, inputs, base_attn_processors, args)
                finite = torch.isfinite(loss.detach()).int()
                if dist.is_initialized():
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if finite.item():
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(module_from_adapter(adapter).trainable_parameters(),
                                                   args.max_grad_norm)
                    optimizer.step()
                if is_main and (global_step == 1 or global_step % args.log_every == 0 or not finite.item()):
                    record = dict(step=global_step, loss=loss.item() if finite.item() else None,
                                  skipped=not finite.item(), lr=optimizer.param_groups[0]["lr"])
                    print(record, flush=True)
                    with log_path.open("a") as f:
                        f.write(json.dumps(record) + "\n")
                if global_step % args.save_every == 0 or global_step == args.max_train_steps:
                    if is_main:
                        module_from_adapter(adapter).save_adapter(args.output_dir / f"step-{global_step}")
                    barrier()
            epoch += 1
    finally:
        cleanup_dist()


if __name__ == "__main__":
    main()
