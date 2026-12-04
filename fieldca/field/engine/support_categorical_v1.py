"""Support-safe categorical sampling; scientific callers run only on XEC Slurm.

Inverse CDF preserves the categorical distribution in exact arithmetic. Float64
arithmetic and CPU uniform draws deliberately CHANGE the old multinomial RNG
stream/trajectory. This is not a bit-for-bit compatibility implementation.
No probability masking, clipping, resampling, fallback, or caller-array mutation.
"""
import torch


def sample_supported(probabilities, generator, allowed=None):
    """Return CPU torch.long indices of shape (N,) for real weights (N, K).

    Input may be a CPU/CUDA tensor. All weights must be finite and nonnegative;
    each nonempty row must have a finite, strictly positive float64 total.
    ``generator`` must be an explicit CPU torch.Generator. Optional ``allowed``
    must be a same-shape boolean tensor: positive mass outside it is an ERROR,
    never silently removed. Invalid input fails before advancing the generator.
    """
    if not isinstance(probabilities, torch.Tensor):
        raise TypeError('probabilities must be a torch.Tensor')
    if probabilities.ndim != 2 or any(int(n) == 0 for n in probabilities.shape):
        raise ValueError('probabilities must have nonempty shape (N, K)')
    if probabilities.is_complex():
        raise TypeError('probabilities must be real')
    if not isinstance(generator, torch.Generator) or generator.device.type != 'cpu':
        raise TypeError('generator must be an explicit CPU torch.Generator')
    weights = probabilities.detach().to(device='cpu', dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError('probabilities must be finite and nonnegative')
    support = None
    if allowed is not None:
        if not isinstance(allowed, torch.Tensor) or allowed.dtype != torch.bool:
            raise TypeError('allowed must be a boolean torch.Tensor')
        if allowed.shape != probabilities.shape:
            raise ValueError('allowed shape must match probabilities')
        support = allowed.detach().to(device='cpu').contiguous()
        if bool(((weights > 0) & ~support).any()):
            raise ValueError('Positive probability outside allowed support')
    cumulative = torch.cumsum(weights, dim=1)
    totals = cumulative[:, -1:]
    if not bool(torch.isfinite(totals).all()) or not bool((totals > 0).all()):
        raise ValueError('Every row must have a finite positive float64 total')
    cdf = (cumulative / totals).contiguous()
    if (not bool(torch.isfinite(cdf).all()) or bool((cdf < 0).any())
            or bool((cdf > 1).any()) or not bool((cdf[:, -1] == 1).all())
            or bool((cdf[:, 1:] < cdf[:, :-1]).any())):
        raise RuntimeError('Invalid normalized monotone CDF; no repair')
    uniforms = torch.rand((weights.shape[0], 1), dtype=torch.float64,
                          device='cpu', generator=generator)
    if (uniforms.shape != totals.shape or uniforms.dtype != torch.float64
            or uniforms.device.type != 'cpu' or not bool(torch.isfinite(uniforms).all())
            or bool((uniforms < 0).any()) or bool((uniforms >= 1).any())):
        raise RuntimeError('CPU uniform draw outside [0, 1); no clipping or redraw')
    # Strict upper bound skips all zero-mass CDF plateaus, including u == 0.
    chosen = torch.searchsorted(cdf, uniforms.contiguous(), right=True).squeeze(1)
    if bool((chosen < 0).any()) or bool((chosen >= weights.shape[1]).any()):
        raise RuntimeError('Categorical index outside support; no fallback')
    rows = torch.arange(weights.shape[0], dtype=torch.long, device='cpu')
    if not bool((weights[rows, chosen] > 0).all()):
        raise RuntimeError('Categorical sampler selected zero probability; no fallback')
    if support is not None and not bool(support[rows, chosen].all()):
        raise RuntimeError('Categorical sampler selected disallowed target; no fallback')
    return chosen.to(dtype=torch.long, device='cpu')
