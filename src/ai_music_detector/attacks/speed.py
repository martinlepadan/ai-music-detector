"""Speed changes and pitch shifts, the manipulations of the authors' "attack" data (ISMIR 2026, section 5.1).

A factor is a frequency ratio: 1.25 moves every frequency up by 25 %, for a speed change as for a pitch shift.
"""

import math
from fractions import Fraction

import pyrubberband
import torch
from torchaudio.functional import resample


def change_speed(waveform: torch.Tensor, factor: float, max_denominator: int = 1000) -> torch.Tensor:
    """`waveform` (..., T) played `factor` times faster, at the same sample rate: every frequency times `factor`,
    about T / factor samples.

    The factor is replaced by the closest fraction whose denominator is at most `max_denominator`.
    """
    fraction = Fraction(factor).limit_denominator(max_denominator)
    return resample(waveform, fraction.numerator, fraction.denominator)


def bin_aligned_factors(
    n: int,
    max_shift: int = 990,
    step: int = 10,
    bins_per_octave: int = 1920,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """`n` factors 2 ** (k / bins_per_octave), with k drawn uniformly among the multiples of `step` in
    [-max_shift, max_shift]: each one is a whole shift on the log-frequency axis. Shape (n,).
    """
    grid = torch.arange(-max_shift, max_shift + step, step)
    k = grid[torch.randint(len(grid), (n,), generator=generator)]
    return 2 ** (k / bins_per_octave)


def continuous_factors(
    n: int, low: float = 0.7, high: float = 1.4, generator: torch.Generator | None = None
) -> torch.Tensor:
    """`n` factors drawn uniformly in [low, high]. Shape (n,)."""
    return low + (high - low) * torch.rand(n, generator=generator)


def pitch_shift(waveform: torch.Tensor, sample_rate: int, factor: float) -> torch.Tensor:
    """(T,) `waveform` with every frequency times `factor` and the same duration, by the Rubber Band library."""
    n_steps = 12 * math.log2(factor)
    return torch.from_numpy(pyrubberband.pitch_shift(waveform.numpy(), sample_rate, n_steps))
