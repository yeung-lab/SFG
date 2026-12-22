# SFG
### Training-free guidance for multimodal diffusion transformers

SFG provides inference-time guidance for image and video generation, without
fine-tuning or additional learned weights.

**Paper:** [Images Talk Back: Guiding MMDiTs by Suppressing Image-to-Text Feedback](https://arxiv.org/abs/2610.13941)

## Reproduce the main experiments

| Experiment | Entry point | What to run |
|---|---|---|
| [FLUX.2 · generation and editing](EXPERIMENTS.md#flux2) | [run_flux2.py](run_flux2.py) | `--preset sfg` for SFG alone, `cfg-sfg` for CFG + SFG, `edit-sfg` for editing |
| [FLUX.1 · generation](EXPERIMENTS.md#flux1) | [run_image.py](run_image.py) | `--model flux-dev` or `--model flux-de-distill` |
| [HunyuanVideo-1.5 · text to video](EXPERIMENTS.md#text-to-video) | [run_video.py](run_video.py) | `--task t2v` for a prompt or a batch |
| [VBench · semantic alignment](EXPERIMENTS.md#vbench-semantic-6) | [run_video.py](run_video.py) | `--semantic6` for the six-dimension CFG + SFG evaluation |

Start with [installation](#installation) and [weights](#prepare-model-weights).
Add `--print-config` to any entry point to inspect its settings without loading a model.
Also available: [SD3 and SD3.5](#sd3-and-sd35), [image to video](#image-to-video)
and [paired rescue and disruption](EXPERIMENTS.md#paired-rescue-and-disruption).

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

Download the model and pass its local directory with `--weights`.

| Model | Weights |
|---|---|
| FLUX.2 [klein] Base 9B | [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) |
| FLUX.1-dev | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) |
| FLUX-de-distill transformer | [InstantX/flux-dev-de-distill-diffusers](https://huggingface.co/InstantX/flux-dev-de-distill-diffusers) |
| HunyuanVideo-1.5 | [Upstream model setup](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) |
| SD3 Medium | [stabilityai/stable-diffusion-3-medium-diffusers](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) |
| SD3.5 Medium | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) |

Use complete Diffusers model directories for image models. FLUX-de-distill
additionally requires a de-distilled transformer directory with
`guidance_embeds=false`; pass it with `--transformer`.
For HunyuanVideo, use the native Base `480p_t2v` or `480p_i2v` weights.

After accepting any required access terms, download only the weights you need:

```bash
hf auth login
hf download black-forest-labs/FLUX.2-klein-base-9B --local-dir models/FLUX.2-klein-base-9B
hf download black-forest-labs/FLUX.1-dev --local-dir models/flux-dev
hf download InstantX/flux-dev-de-distill-diffusers --local-dir models/flux-de-distill
hf download tencent/HunyuanVideo-1.5 --local-dir models/HunyuanVideo-1.5
hf download stabilityai/stable-diffusion-3.5-medium --local-dir models/sd35m
```

The downloaded `models/flux-de-distill` directory itself is the transformer
directory to pass to `--transformer`.

## FLUX.2 and FLUX.1

Provide a text file with one prompt per line. Example prompts are included in
[examples/prompts.txt](examples/prompts.txt).

```bash
# FLUX.2 [klein] Base 9B · SFG alone
python run_flux2.py --preset sfg --weights models/FLUX.2-klein-base-9B \
  --prompt-file examples/prompts.txt --output outputs/klein-sfg

# FLUX.1-dev · switch to the FLUX.1 environment first
python run_image.py --model flux-dev --weights models/flux-dev \
  --prompt-file examples/prompts.txt --output outputs/flux-dev

# FLUX-de-distill
python run_image.py --model flux-de-distill --weights models/flux-dev \
  --transformer models/flux-de-distill \
  --prompt-file examples/prompts.txt --output outputs/flux-de-distill
```

FLUX.2 saves images directly to `OUTPUT/`; FLUX.1 saves to `OUTPUT/result/`.
Use a fresh directory per run. For FLUX.1, use `--batch-size 1` to reduce memory usage.

## Text to video

Create a prompt manifest, then launch generation:

```bash
# Text-to-video
python prepare_video_manifest.py \
  --prompt 'A boat moves across a calm lake.' --output t2v.jsonl

torchrun --standalone --nproc_per_node=1 run_video.py --task t2v \
  --weights models/HunyuanVideo-1.5 \
  --manifest t2v.jsonl --output outputs/t2v
```

## VBench semantic alignment

Use the [Semantic-6 protocol](EXPERIMENTS.md#vbench-semantic-6) for object class,
multiple objects, human action, color, spatial relationships and overall consistency.
This preset uses prompt-only guidance with CFG, unlike the T2V example above.

```bash
python evaluation/video_manifest.py VBench/vbench/VBench_full_info.json --split AB > video.jsonl
torchrun --standalone --nproc_per_node=8 run_video.py --semantic6 \
  --weights models/HunyuanVideo-1.5 --manifest video.jsonl --output outputs/semantic-sfg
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

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{yang2026imagestalkback,
  title={Images Talk Back: Guiding {MMDiTs} by Suppressing Image-to-Text Feedback},
  author={Yang, Yucheng and Sun, Xiaoxiao and Yang, Shusheng and Chen, Jiakang and Yeung-Levy, Serena},
  journal={arXiv preprint arXiv:2610.13941},
  year={2026},
  doi={10.48550/arXiv.2610.13941},
  url={https://arxiv.org/abs/2610.13941}
}
```

## Acknowledgments

Built on [Diffusers](https://github.com/huggingface/diffusers),
[Stable Diffusion](https://github.com/Stability-AI),
[FLUX](https://github.com/black-forest-labs/flux), and
[HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5).
Third-party code and model weights retain their respective licenses;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
