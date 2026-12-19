"""FLUX.2 [klein] Base 9B: prompt-only SFG, editing, and matched controls."""
import argparse
import json
import os
from pathlib import Path

# One conditional pass per step, plus one unconditional pass if CFG > 1
# and one auxiliary pass if the perturbation is active.
PRESETS = {
    "cfg": dict(cfg=4., omega=0., u_x=0.),
    "cfg-sfg": dict(cfg=4., omega=28., u_x=-1.),
    "sfg": dict(cfg=1., omega=30., u_x=-1.25),
    "cfg-sfg-dc": dict(cfg=4., omega=28., u_x=-1., dc_only=True),
    "edit-cfg": dict(cfg=4., omega=0., u_x=0.),
    "edit-sfg": dict(cfg=4., omega=12., u_x=-1.25, dual_layers=[0, 1, 2, 3]),
    "cfg-pag": dict(cfg=4., method="pag", scale=3.),
    "cfg-seg": dict(cfg=4., method="seg", scale=3.),
    "cfg-s2": dict(cfg=4., method="s2", scale=.25),
}


def config_for(preset, multiplier=1.):
    cfg = dict(steps=25, **PRESETS[preset])
    if "method" in cfg:
        cfg["scale"] *= multiplier
    else:
        if multiplier != 1:
            raise ValueError("The multiplier sweep is for PAG, SEG and S2")
        cfg.update(u_s=0., text_scope="prompt", single_layers=[], start_step=0, end_step=None,
                   normclip_tau=999., residual="raw", lowpass=0)
        cfg.setdefault("dual_layers", list(range(8)))
    return cfg


def install(pipe, settings):
    cfg = dict(settings)
    cfg.pop("steps")
    cfg.pop("cfg")
    if "method" in cfg:
        from image.flux2_guidance import install_guidance
        return install_guidance(pipe, **cfg, blocks="mid", seg_sigma=9999999., s2_k=3, s2_start=1)
    from image.flux2_sfg import install_sfg
    return install_sfg(pipe, **cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path)
    p.add_argument("--preset", choices=PRESETS, required=True)
    p.add_argument("--multiplier", type=float, choices=[.25, .5, 1, 1.5, 2], default=1.)
    p.add_argument("--output", type=Path)
    p.add_argument("--prompt-file", type=Path, help="One prompt per line, without repeats for GenEval2")
    p.add_argument("--items", type=Path, help="GEdit items_en.jsonl; image paths relative to this file")
    p.add_argument("--geneval2", action="store_true", help="Sample zero: seed 42+2*i, even output names")
    p.add_argument("--localization", action="store_true", help="64 paired GenEval2 prompts: 2:258:4")
    p.add_argument("--print-config", action="store_true")
    args = p.parse_args()
    cfg = config_for(args.preset, args.multiplier)
    editing = args.preset.startswith("edit-")
    if args.localization and args.preset not in ("cfg-sfg", "cfg-sfg-dc"):
        p.error("Use cfg-sfg or cfg-sfg-dc for the paired diagnostic")
    stride = 2 if args.geneval2 or args.localization else 1
    if editing and stride != 1:
        p.error("GenEval2 is not an editing benchmark")
    if args.print_config:
        print(json.dumps(dict(**cfg, seed=42, stride=stride, localization=args.localization), indent=2))
        return
    if not args.weights or not args.output:
        p.error("Provide --weights and a fresh --output directory")
    if editing:
        if not args.items or args.prompt_file:
            p.error("Editing requires --items instead of --prompt-file")
        items = [json.loads(s) for s in args.items.read_text().splitlines() if s.strip()]
        if [x["idx"] for x in items] != list(range(len(items))):
            p.error("GEdit indices must be contiguous from zero")
    else:
        if not args.prompt_file or args.items:
            p.error("Provide --prompt-file instead of --items")
        items = args.prompt_file.read_text().splitlines()
        if not all(s.strip() for s in items):
            p.error("Empty prompt")
        if stride == 2 and len(items) != 800:
            p.error("Pass the original 800 prompts, not the repeated 1600-line file")
    if not items:
        p.error("Empty input")

    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    indices = range(2, 258, 4) if args.localization else range(len(items))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    paths = [(i, output / f"{i*stride:05d}.png") for i in indices[rank::world]]
    if not paths:
        return
    if any(path.exists() for _, path in paths):
        raise FileExistsError("Use a fresh output directory")
    pipe = Flux2KleinPipeline.from_pretrained(
        str(args.weights), torch_dtype=torch.bfloat16, local_files_only=True).to(device)
    if pipe.config.is_distilled or len(pipe.transformer.transformer_blocks) != 8:
        raise ValueError("Expected the undistilled FLUX.2 [klein] Base 9B")
    pipe.set_progress_bar_config(disable=True)
    state = install(pipe, cfg)
    steps = cfg["steps"]
    expected = steps if cfg.get("omega") or cfg.get("scale") else 0
    if rank == 0:
        (output / "run_config.json").write_text(json.dumps(
            dict(preset=args.preset, seed=42, stride=stride, localization=args.localization, **cfg), indent=2))
    for i, path in paths:
        seed = 42 + stride*i
        if "set_seed" in state:
            state["set_seed"](1_000_000 + seed)
        if editing:
            source = Image.open(args.items.parent / items[i]["image"]).convert("RGB")
            inputs = dict(prompt=items[i]["instruction"], image=source)
        else:
            inputs = dict(prompt=items[i], height=1024, width=1024)
        seen = len(state["steps_seen"])
        perturbed = state["perturbed_calls"]
        uncond = state["unconditional_calls"]
        with torch.inference_mode():
            image = pipe(**inputs, guidance_scale=cfg["cfg"], num_inference_steps=steps,
                         generator=torch.Generator(device=device).manual_seed(seed)).images[0]
        if (state["steps_seen"][seen:] != list(range(steps))
                or state["perturbed_calls"] - perturbed != expected
                or state["unconditional_calls"] - uncond != (steps if cfg["cfg"] > 1 else 0)):
            raise RuntimeError(f"Unexpected forward-pass schedule at index {i}")
        tmp = path.with_suffix(".png.tmp")
        image.save(tmp, format="PNG")
        tmp.replace(path)


if __name__ == "__main__":
    main()
