# Experiment commands

Run from the repository root. Use the image and video environments in [README](README.md)
and a separate Python 3.11 environment for FLUX.2. Supply local model and benchmark
paths. The samplers accept `--print-config` without loading weights. Use separate
output directories for each run. Model downloads, benchmark scorers and judge
ratings are not bundled.

## SD3.5 and FLUX.1: failure rescue and success disruption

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

## FLUX.2 [klein] Base 9B

```bash
pip install -r requirements-flux2.txt
python run_flux2.py --weights models/FLUX.2-klein-base-9B --preset cfg-sfg \
  --geneval2 --prompt-file geneval2.txt --output outputs/klein
```

Use the 800 GenEval2 prompts once each in order; score sample zero (even file
indices). Other presets: `cfg`, `sfg`, `cfg-pag`, `cfg-seg`, `cfg-s2`.
Omit `--geneval2` for HPSv2.1 or T2I-CompBench (one prompt per line, eight
equally weighted categories for the latter).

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

## Local checks

Run `python -m unittest discover -s tests` for the packaging checks.
Run `python tests/check_flux2.py` in the FLUX.2 environment for CPU model tests.
These checks do not compute benchmark scores.
