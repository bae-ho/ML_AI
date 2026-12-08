"""Parametric synthetic lighting (under-the-spotlight).

One generator is shared by
  * C-2 fitting: synthetic lighting variants of validation good images (spotlight / gradient / exposure)
  * A v1 training augmentation (spotlight / gradient), and
  * the global-brightness control (same sampled field, replaced by a spatially uniform gain with the same
    intensity budget).
A lighting change is a multiplicative gain field G(x) applied to the RGB image in [0, 1]:
    I'(x) = clip(I(x) * G(x), 0, 1).

The parameter ranges below are fixed a priori (pre-registered in README before any C-2 / A run) from the
MVTec AD 2 paper's description of the additional light sources (spotlights creating highlights /
uneven illumination / brightness gradients, exposure-time changes). They were NOT fitted to test data.
"""
import math

import numpy as np
import torch

# ---- pre-registered parameter ranges -------------------------------------------------------------
SPOTLIGHT = dict(
    n_spots=(1, 2),            # number of spots, uniform integer
    peak_gain=(1.3, 2.5),      # multiplicative gain at the spot centre
    sigma_frac=(0.08, 0.30),   # Gaussian std of the major axis, fraction of the image short side
    aspect=(0.5, 1.0),         # minor/major axis ratio
    # centre: uniform over the image; orientation: uniform in [0, pi)
)
GRADIENT = dict(
    end_to_end_ratio=(1.3, 2.5),  # brightest/darkest gain across the image along the ramp
    # direction: uniform in [0, 2 pi); log-gain ramp is zero-mean over the image
)
EXPOSURE = dict(
    gain=(0.7, 1.4),           # global gain, log-uniform; only used for C-2 fitting variants
)
A_AUGMENT = dict(p=0.5, kinds=('spotlight', 'gradient'))  # per training image, image count unchanged


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def sample(rng: np.random.Generator, kind: str) -> dict:
    """Sample parameters of one lighting change (image-size independent, coordinates in [0, 1])."""
    if kind == 'spotlight':
        spots = []
        for _ in range(int(rng.integers(SPOTLIGHT['n_spots'][0], SPOTLIGHT['n_spots'][1] + 1))):
            spots.append(dict(cy=_u(rng, (0, 1)), cx=_u(rng, (0, 1)), peak=_u(rng, SPOTLIGHT['peak_gain']),
                              sigma=_u(rng, SPOTLIGHT['sigma_frac']), aspect=_u(rng, SPOTLIGHT['aspect']),
                              theta=_u(rng, (0, math.pi))))
        return dict(kind=kind, spots=spots)
    if kind == 'gradient':
        return dict(kind=kind, ratio=_u(rng, GRADIENT['end_to_end_ratio']), theta=_u(rng, (0, 2 * math.pi)))
    if kind == 'exposure':
        lo, hi = EXPOSURE['gain']
        return dict(kind=kind, gain=float(math.exp(rng.uniform(math.log(lo), math.log(hi)))))
    raise ValueError(kind)


def log_gain_field(params: dict, h: int, w: int, device='cpu') -> torch.Tensor:
    """log G(x) as a (h, w) float32 tensor."""
    yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
    short = min(h, w)
    kind = params['kind']
    if kind == 'spotlight':
        g = torch.ones(h, w, device=device)
        for s in params['spots']:
            dy, dx = yy - s['cy'] * (h - 1), xx - s['cx'] * (w - 1)
            c, si = math.cos(s['theta']), math.sin(s['theta'])
            u, v = c * dx + si * dy, -si * dx + c * dy
            sig_u, sig_v = s['sigma'] * short, s['sigma'] * short * s['aspect']
            g = g + (s['peak'] - 1) * torch.exp(-0.5 * ((u / sig_u) ** 2 + (v / sig_v) ** 2))
        return torch.log(g)
    if kind == 'gradient':
        proj = math.cos(params['theta']) * xx + math.sin(params['theta']) * yy
        proj = (proj - proj.min()) / (proj.max() - proj.min())          # 0..1 along the ramp
        logg = proj * math.log(params['ratio'])
        return logg - logg.mean()
    if kind == 'exposure':
        return torch.full((h, w), math.log(params['gain']), device=device)
    raise ValueError(kind)


def budget(logg: torch.Tensor) -> float:
    """Intensity budget of a lighting change = mean |log G| over the image."""
    return float(logg.abs().mean())


def matched_global(logg: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Spatially uniform log-gain with the same intensity budget as `logg` (global-brightness control).
    Sign: that of the mean log-gain (spotlights brighten); random if the field is zero-mean (gradients)."""
    m = float(logg.mean())
    sign = math.copysign(1.0, m) if abs(m) > 1e-6 else float(rng.choice([-1.0, 1.0]))
    return torch.full_like(logg, sign * budget(logg))


def apply(x: torch.Tensor, logg: torch.Tensor) -> torch.Tensor:
    """x: (..., 3, h, w) in [0, 1]; logg: (h, w)."""
    return torch.clip(x * torch.exp(logg), 0, 1)


class LightingAugmentation:
    """Training-time augmentation for the memory bank (applied to the input, image count unchanged).
    mode: None (baseline) | 'spotlight' (A v1) | 'global_matched' (global-brightness control)."""

    def __init__(self, mode=None, p=A_AUGMENT['p'], seed=0):
        assert mode in (None, 'spotlight', 'global_matched'), mode
        self.mode, self.p = mode, p
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode is None or self.rng.uniform() >= self.p:
            return x
        kind = A_AUGMENT['kinds'][int(self.rng.integers(0, len(A_AUGMENT['kinds'])))]
        logg = log_gain_field(sample(self.rng, kind), x.shape[-2], x.shape[-1], device=x.device)
        if self.mode == 'global_matched':
            logg = matched_global(logg, self.rng)
        return apply(x, logg)
