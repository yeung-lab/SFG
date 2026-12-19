# Experiment commands

Run from the repository root. Use the image and video environments in [README](README.md)
and a separate Python 3.11 environment for FLUX.2. Supply local model and benchmark
paths. The samplers accept `--print-config` without loading weights. Use separate
output directories for each run. Model downloads, benchmark scorers and judge
ratings are not bundled.

## SD3.5 and FLUX.1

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

The provided dev/eval files are independent GenEval-template sets, not the
official benchmark. Replace `eval` with `dev` for development and pass
`--metadata evaluation/dev_metadata.jsonl` to the pairing script. The SD3.5
controls use `sd35-pag`, `sd35-seg` or `sd35-s2`. For FLUX.1 use
`--preset flux1-paired --weights models/flux-dev --transformer models/flux-de-distill`.
Keep prompt order and batching fixed. Output file numbers are flat image indices.

For the iSFG window sweep, use `--preset isfg-10`, `isfg-20`, `isfg-30` or `isfg-40`
with the HPS prompt list. Use the same preset with `--baseline` for CFG.
The iSFG noise layout requires an A800 or compatible CUDA grid (e.g. H100).
For strength sweeps pass `--u-s` and `--u-x` as a signed pair.
`python evaluation/paired_hps.py base.json guided.json` compares HPSv2.1
files with `hpsv21` and `per_image` (index, prompt, style, hps), using NumPy.

For artifact review, prepare the official GenEval list with six samples per
prompt. Use `flux1-artifacts` with that **complete** list for both arms; the
sampler applies the saved indices. Only send the anonymous files to the judge.

```bash
python evaluation/artifacts.py prepare outputs/flux-cfg/result outputs/flux-sfg/result blind
python evaluation/artifacts.py report ratings.json
```

The ratings JSON maps each anonymous filename to an integer severity
(0 none, 1 minor, 2 moderate, higher values more severe).

## FLUX.2 [klein] Base 9B

```bash
pip install -r requirements-flux2.txt
python run_flux2.py --weights models/FLUX.2-klein-base-9B --preset cfg-sfg \
  --geneval2 --prompt-file geneval2.txt --output outputs/klein
```

Use the 800 GenEval2 prompts once each in order; score sample zero (even file
indices). For the matched frequency diagnostic, add `--localization` to both
`cfg-sfg` and `cfg-sfg-dc`. Other presets: `cfg`, `sfg`, `cfg-pag`, `cfg-seg`,
`cfg-s2`. Omit `--geneval2` for HPSv2.1 or T2I-CompBench (one prompt per line,
eight equally weighted categories for the latter).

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

## Video

Use [VBench](https://github.com/Vchitect/VBench) revision 45e79ec.
Use `--split B` for the held-out subset. Repeat generation with `--baseline`
and a different output path. Run VBench on the same six semantic dimensions
for both directories before aggregating its per-video JSON results.

```bash
python evaluation/video_manifest.py VBench/vbench/VBench_full_info.json --split AB > video.jsonl
torchrun --standalone --nproc_per_node=8 run_video.py --semantic6 --weights models/HunyuanVideo-1.5 \
  --manifest video.jsonl --output outputs/video
python evaluation/report_vbench_semantic.py --constants VBench/scripts/constant.py \
  --result cfg=cfg.json --result sfg=sfg.json --baseline cfg --output video-report.json
```

## SD3 Medium distillation

```bash
torchrun --standalone --nproc_per_node=8 train_sd3_lora.py --model models/sd3m \
  --image-root coco/val2014 --annotations coco/annotations/captions_val2014.json --output-dir outputs/lora
python run_image.py --model sd3m --adapter outputs/lora/step-6000 --weights models/sd3m \
  --prompt-file prompts.txt --output outputs/student
```

Use `--preset sd3-teacher` instead of `--model sd3m --adapter ...` for the
teacher. Add `--baseline` to the teacher command for the unmodified model.

## Local checks

Run `python -m unittest discover -s tests` for the packaging checks.
Run `python tests/check_sd3.py` and `python tests/check_flux2.py` in their
respective environments for CPU model tests. These do not compute benchmark scores.
