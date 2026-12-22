# Semantic Feedback Guidance (SFG)

[**Images Talk Back: Guiding MMDiTs by Suppressing Image-to-Text Feedback**](https://arxiv.org/abs/2610.13941)

In a multimodal diffusion transformer, image tokens can change the text
representations that guide later denoising steps. If the evolving image
already conflicts with the prompt, this feedback can reinforce the error.
SFG adjusts the exchange between the two streams during sampling, without
fine-tuning the model or adding learned parameters.

## Experiments

| Task | Models | Implementation |
|---|---|---|
| Text-to-image generation | [FLUX.2 \[klein\] Base 9B](EXPERIMENTS.md#flux2) | [SFG alone and SFG with classifier-free guidance (CFG)](run_flux2.py) |
| Text-to-image generation | [FLUX.1](EXPERIMENTS.md#flux1), [SD3 Medium and SD3.5 Medium](EXPERIMENTS.md#sd3-and-sd35) | [Image sampling with configurable guidance strength and timing](run_image.py) |
| Instruction-based image editing | FLUX.2 \[klein\] Base 9B | [Editing and GEdit-Bench evaluation](EXPERIMENTS.md#image-editing) |
| Text-to-video generation | HunyuanVideo-1.5 | [Video sampling from text prompts](EXPERIMENTS.md#text-to-video) |
| Image-to-video generation | HunyuanVideo-1.5 | [Joint guidance with a reference image and a text prompt](EXPERIMENTS.md#image-to-video) |

## Evaluation

### Image generation and editing

- **[FLUX.2 generation](EXPERIMENTS.md#flux2).** Compare SFG alone, CFG and
  CFG + SFG on GenEval2, HPSv2.1 and T2I-CompBench. Additional guidance
  presets include PAG, SEG and S²-Guidance.
- **[FLUX.2 editing](EXPERIMENTS.md#image-editing).** GEdit-Bench-EN measures
  how well an edit follows the instruction, preserves unrelated content
  and maintains perceptual quality.
- **[FLUX.1](EXPERIMENTS.md#flux1).** Compare generation with and without SFG
  using matched prompts and seeds. GenEval and T2I-CompBench assess prompt
  alignment; HPSv2.1 measures predicted human preference.
- **[SD3 Medium](EXPERIMENTS.md#sd3-and-sd35).** Evaluate SFG without CFG
  on GenEval and T2I-CompBench, including object counts, spatial relations
  and attribute binding.
- **[SD3.5 Medium](EXPERIMENTS.md#sd3-and-sd35).** Compare CFG with CFG + SFG
  on HPSv2.1 and GenEval. The paired experiments also include PAG, SEG
  and S²-Guidance.

The [paired analysis](EXPERIMENTS.md#paired-rescue-and-disruption) in this
release covers SD3.5 Medium only. It counts CFG failures that guidance
corrects and CFG successes that it disrupts, using 578 additional GenEval-style
prompts with two seeds each, separate from the standard GenEval evaluation.

### Video generation with HunyuanVideo-1.5

- **[Text to video (T2V)](EXPERIMENTS.md#text-to-video).** Evaluate visual
  quality and temporal consistency with VBench, including subject and
  background consistency, flicker, motion smoothness and dynamic degree.
- **[Text–video alignment](EXPERIMENTS.md#vbench-semantic-6).** The separate
  VBench Semantic-6 preset compares CFG with CFG + SFG on object class,
  multiple objects, human action, color, spatial relationships and overall
  consistency. The public manifest contains 523 prompts, including 260
  held out from configuration selection.
- **[Image to video (I2V)](EXPERIMENTS.md#image-to-video).** Apply SFG jointly
  to the reference image and prompt. VBench-I2V assesses how well generated
  videos preserve the subject and background of the reference image,
  alongside motion and visual quality.

The repository provides samplers, [paired GenEval analysis](evaluation/paired_geneval.py),
a [GEdit-Bench judge interface](evaluation/gedit_judge.py) and
[VBench score aggregation](evaluation/report_vbench_semantic.py).
Benchmark datasets and external scorers are installed separately.

## Getting started

See the [experiment guide](EXPERIMENTS.md) for [installation](EXPERIMENTS.md#installation),
[model weights](EXPERIMENTS.md#prepare-model-weights), generation commands and
evaluation protocols. The repository includes [example prompts](examples/prompts.txt).
Use `--print-config` to inspect a sampling configuration without loading model weights.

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
