"""Reproduce on compatible CUDA GPUs the torch.randn values an A800 (108 SMs) draws for a fresh CUDA generator.

PyTorch's CUDA normal_ kernel (ATen/native/cuda/DistributionTemplates.h, calc_execution_policy + distribution_nullary_kernel) runs
grid = min(SMs * maxThreadsPerSM / 256, ceil(numel / 256)) blocks of 256 threads; thread idx does curand_init(seed, idx, offset) and
each curand_normal4 call fills elements idx + T*ii (ii = 0..3, T = 256 * grid). The Philox state of a thread depends only on
(seed, idx, offset), not on the grid, so the value of every element is 'component ii of thread idx' and only the element -> (idx, ii)
mapping depends on the GPU. For an A800 grid Ga (Ta threads) and a tensor with numel <= 4 * Ta (one normal4 call per thread), element
e = ii * Ta + idx. On this GPU we draw ncomp * Th values (Th = this GPU's full thread count, so the grid is the full grid and element
ii * Th + idx = component ii of thread idx) and gather. dtype is passed through, so the float -> dtype cast is the kernel's own.
"""
import math
import torch

BLOCK, THREADS_PER_SM = 256, 2048  # sm_80 / sm_90: 2048 threads per SM


def emulated_randn(shape, seed, device, dtype, target_sms=108):
    numel = math.prod(shape)
    ga = min(target_sms * THREADS_PER_SM // BLOCK, -(-numel // BLOCK)); ta = BLOCK * ga
    if numel > 4 * ta:
        raise ValueError(f'numel {numel} needs more than one normal4 call per thread (not implemented)')
    props = torch.cuda.get_device_properties(device)
    th = BLOCK * (props.multi_processor_count * getattr(props, "max_threads_per_multi_processor", THREADS_PER_SM) // BLOCK)
    if th < ta:
        raise ValueError('this GPU has fewer threads than the target grid')
    ncomp = -(-numel // ta)
    g = torch.Generator(device=device).manual_seed(int(seed))
    big = torch.randn((ncomp * th,), generator=g, device=device, dtype=dtype)
    e = torch.arange(numel, device=device)
    return big[(e // ta) * th + (e % ta)].reshape(shape).contiguous()


def install(pipe, target_sms=108):
    """Replace pipe.prepare_latents (diffusers SD3 signature) so that fresh latents are the target-GPU noise for the generator's seed."""
    orig = pipe.prepare_latents

    def prepare_latents(batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        if latents is not None or not isinstance(generator, list):
            return orig(batch_size, num_channels_latents, height, width, dtype, device, generator, latents)
        if len(generator) != batch_size:
            raise ValueError("Expected one generator per image")
        shape = (1, num_channels_latents, int(height) // pipe.vae_scale_factor, int(width) // pipe.vae_scale_factor)
        return torch.cat([emulated_randn(shape, g.initial_seed(), device, dtype, target_sms)
                          for g in generator], 0)

    pipe.prepare_latents = prepare_latents
    return pipe
