"""Per-image SD3.5 noise in the A800 torch.randn layout."""

import math
import warnings

import torch


A800_STRIDE = 108 * 2048


def _remap(draw, size, target_stride):
    # Each CUDA thread emits four normals, ordered by component then thread.
    return draw[:, :target_stride].reshape(-1)[:size]


def initial_latents(shape, generators, device, dtype):
    props = torch.cuda.get_device_properties(device)
    threads = getattr(props, "max_threads_per_multi_processor", None)
    if threads is None:  # Older torch builds do not expose the CUDA attribute.
        threads = 1536 if (props.major, props.minor) in {(8, 6), (8, 9), (12, 0)} else 2048
    stride = props.multi_processor_count * (threads // 256) * 256
    size = math.prod(shape)
    if stride < min(size, A800_STRIDE):
        warnings.warn("CUDA grid too small for A800 noise; using native per-image noise.")
        return None
    if stride == A800_STRIDE or size <= A800_STRIDE:
        return None  # The pipeline already draws the reference layout.

    components = (size + A800_STRIDE - 1) // A800_STRIDE
    samples = []
    for generator in generators:
        draw = torch.randn((components, stride), generator=generator, device=device, dtype=dtype)
        samples.append(_remap(draw, size, A800_STRIDE).view(shape))
    return torch.stack(samples)
