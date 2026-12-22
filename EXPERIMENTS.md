# Experiment commands

Run the commands from the repository root. Use a fresh output directory for
each run. Supply model weights, benchmark data and external scorers separately.
All sampling entry points accept `--print-config` without loading weights.

## Installation

Use a CUDA GPU and a separate Python environment for each model family.

```bash
git clone https://github.com/yeung-lab/SFG.git
cd SFG

# FLUX.2 [klein] Base 9B
python3.11 -m venv .venv-flux2
source .venv-flux2/bin/activate
python -m pip install -r requirements-flux2.txt
```

For FLUX.1, SD3 or SD3.5, install `requirements-image.txt` in a separate
Python 3.10+ environment. For HunyuanVideo-1.5, in a fresh video environment:

```bash
pip install -r video/third_party/HunyuanVideo-1.5/requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
```

Install a PyTorch build compatible with your CUDA environment before installing
FlashAttention.

## Prepare model weights

Set `--weights` to a local checkpoint directory. Image models use the
Diffusers directory layout. For HunyuanVideo-1.5, follow the
[upstream setup](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
and select the Base weights for the task (`480p_t2v` or `480p_i2v`).

## FLUX.2

Use the undistilled [klein] Base 9B checkpoint. For a quick example:

```bash
python run_flux2.py --preset sfg --weights models/FLUX.2-klein-base-9B \
  --prompt-file examples/prompts.txt --output outputs/klein-example
```

FLUX.2 writes images directly to `OUTPUT/`. To compare SFG alone with CFG + SFG on GenEval2:

```bash
python run_flux2.py --weights models/FLUX.2-klein-base-9B --preset sfg \
  --geneval2 --prompt-file geneval2.txt --output outputs/klein-sfg
python run_flux2.py --weights models/FLUX.2-klein-base-9B --preset cfg-sfg \
  --geneval2 --prompt-file geneval2.txt --output outputs/klein-cfg-sfg
```

Use the 800 GenEval2 prompts once each in order; score sample zero (even file
indices). Other presets: `cfg`, `cfg-pag`, `cfg-seg`, `cfg-s2`.
Omit `--geneval2` for HPSv2.1 or T2I-CompBench (one prompt per line, eight
equally weighted categories for the latter).

## Image editing

For editing, extract the GEdit-Bench Arrow shards with PyArrow and Pillow;
use `edit-cfg` for the matched control. Run the judge in the
[Step1X-Edit](https://github.com/stepfun-ai/Step1X-Edit) GEdit-Bench
environment (revision 4cca05d, including qwen-vl-utils).

```bash
python evaluation/extract_gedit_pa.py data/gedit data/en
python run_flux2.py --weights models/FLUX.2-klein-base-9B --preset edit-sfg \
  --items data/en/items_en.jsonl --output outputs/edit
GEDIT_DIR=Step1X-Edit/GEdit-Bench JUDGE_WEIGHTS=models/Qwen2.5-VL-72B-Instruct \
  python evaluation/gedit_judge.py data/en/items_en.jsonl data/en outputs/edit scores.jsonl summary.json
```

## FLUX.1

Keep prompts and seeds fixed across methods. For the second command,
pass the separate transformer directory (`guidance_embeds=false`) via
`--transformer`. See the [sampler](image/flux_dedistill.py) for the checkpoint identifier.

```bash
python run_image.py --model flux-dev --weights models/flux-dev \
  --prompt-file examples/prompts.txt --output outputs/flux-dev
python run_image.py --model flux-de-distill --weights models/flux-dev \
  --transformer models/flux-de-distill --prompt-file examples/prompts.txt \
  --output outputs/flux-de-distill
```

FLUX.1 writes images to `OUTPUT/result/`. Use `--batch-size 1` to reduce memory usage.
For a matched control, add `--baseline` and change the output directory.
The [paired experiment](#paired-rescue-and-disruption) uses its own preset.

## Text to video

Use the HunyuanVideo-1.5 Base `480p_t2v` checkpoint. The standard preset
runs 25 steps with SFG active for the first 7, without CFG.

```bash
python prepare_video_manifest.py --prompt 'A boat moves across a calm lake.' --output t2v.jsonl
torchrun --standalone --nproc_per_node=1 run_video.py --task t2v \
  --weights models/HunyuanVideo-1.5 --manifest t2v.jsonl --output outputs/t2v
```

## VBench Semantic-6

Use [VBench](https://github.com/Vchitect/VBench/tree/45e79ec14e69a2187202c675d2dbce1a71843d53)
revision `45e79ec` in `VBench/`. The [public manifest](evaluation/vbench_seeds.tsv)
specifies one seed per prompt: 523 videos per arm for `AB`, including 260
held-out prompts in `B`. Use `--split B` for a held-out-only run. The
`--semantic6` preset uses CFG 6 and applies SFG to prompt tokens for the
first 7 of 25 steps.

```bash
python evaluation/video_manifest.py VBench/vbench/VBench_full_info.json --split AB > video.jsonl
torchrun --standalone --nproc_per_node=8 run_video.py --semantic6 \
  --weights models/HunyuanVideo-1.5 --manifest video.jsonl --output outputs/semantic-sfg
torchrun --standalone --nproc_per_node=8 run_video.py --semantic6 --baseline \
  --weights models/HunyuanVideo-1.5 --manifest video.jsonl --output outputs/semantic-cfg
```

Score the MP4s from each arm with VBench on `object_class`, `multiple_objects`,
`human_action`, `color`, `spatial_relationship` and `overall_consistency`.
Use the same split for both arms. Pass the resulting per-video JSON files
as `cfg.json` and `sfg.json` below. Report `semantic_score_percent`, the
normalized six-dimension aggregate, not a full VBench Total score.

```bash
python evaluation/report_vbench_semantic.py --constants VBench/scripts/constant.py \
  --result cfg=cfg.json --result sfg=sfg.json --baseline cfg --output video-report.json
```

## SD3 and SD3.5

```bash
python run_image.py --model sd35m --weights models/sd35m \
  --prompt-file examples/prompts.txt --output outputs/sd35m
python run_image.py --model sd3m --weights /path/to/SD3-medium \
  --prompt-file examples/prompts.txt --output outputs/sd3m
```

## Image to video

```bash
python prepare_video_manifest.py \
  --prompt 'The subject slowly turns its head.' \
  --reference-image /path/to/reference.png --output i2v.jsonl

torchrun --standalone --nproc_per_node=1 run_video.py --task i2v \
  --weights models/HunyuanVideo-1.5 \
  --manifest i2v.jsonl --output outputs/i2v
```

Use `--offloading` to enable model offloading or `--resume` to resume a run.

## Multi-GPU generation

For image generation, replace `python` with
`torchrun --standalone --nproc_per_node=8`.
For video generation, set `--nproc_per_node=8` with a multi-row manifest.
Each GPU loads a complete model and processes independent samples.

## Paired rescue and disruption

Generate two images for each of the 578 GenEval-template prompts. This set
is separate from the official GenEval benchmark. Keep prompt order, seeds
and batching fixed across methods. Compare each method to its own model's CFG.

```bash
python evaluation/geneval_format.py prepare-prompts --metadata-jsonl evaluation/eval_metadata.jsonl \
  --samples-per-prompt 2 --output-prompts eval.txt --output-map eval.json
torchrun --standalone --nproc_per_node=8 run_image.py --preset sd35-paired \
  --weights models/sd35m --prompt-file eval.txt --output outputs/cfg --baseline
torchrun --standalone --nproc_per_node=8 run_image.py --preset sd35-paired \
  --weights models/sd35m --prompt-file eval.txt --output outputs/sfg
python evaluation/geneval_format.py format-images --map eval.json \
  --img-dir outputs/sfg/result --output-dir outputs/sfg/geneval
```

Format both arms, then run the [GenEval evaluator](https://github.com/djghosh13/geneval)
on each formatted directory. Pair its JSONL outputs:

```bash
python evaluation/paired_geneval.py cfg.jsonl sfg.jsonl
```

For the SD3.5 controls, use `sd35-pag`, `sd35-seg` or `sd35-s2`. For FLUX.1 use
`--preset flux1-paired --weights models/flux-dev --transformer models/flux-de-distill`.
Run FLUX.1 with and without `--baseline` in separate output directories.

Rescue is the fraction of CFG failures that become successes. Disruption is
the fraction of CFG successes that become failures. Net gain counts rescues
minus disruptions, not the difference between the two rates.

## Local checks

Run `python -m unittest discover -s tests` for the packaging checks.
Run `python tests/check_flux2.py` in the FLUX.2 environment for CPU model tests.
These checks do not compute benchmark scores.
