import math

import torch
import torch.nn.functional as F
from torch import nn


def log_band(
    fakeprints: torch.Tensor, sample_rate: float, fmin: float, fmax: float, bins_per_octave: int = 1920
) -> torch.Tensor:
    """Full-spectrum fakeprints (..., n_fft // 2 + 1) linearly interpolated at fmin * 2 ** (k / bins_per_octave).

    k runs over ceil(bins_per_octave * log2(fmax / fmin)) bins. On this axis a speed change is a shift.
    """
    n_fft = (fakeprints.shape[-1] - 1) * 2

    if fmax >= sample_rate:
        raise ValueError("`fmax` has to be less than `sample_rate`.")

    bound = math.ceil(bins_per_octave * math.log2(fmax / fmin))
    k = torch.arange(bound)
    fk = fmin * 2 ** (k / bins_per_octave)
    positions = fk / (sample_rate / n_fft)
    low = positions.floor().long()
    alpha = positions - low
    return (1 - alpha) * fakeprints[..., low] + alpha * fakeprints[..., (low + 1)]


def factor_to_lag(attack_factors: torch.Tensor, n_bins: int, bins_per_octave: int = 1920) -> torch.Tensor:
    """Index (long) of the cross-correlation where a track sped up by `attack_factors` should peak.

    No speed change peaks at the zero-lag index of a "same"-padded `conv1d` over `n_bins` bins.
    """
    center = (n_bins - 1) // 2
    return center + torch.round(torch.log2(attack_factors) * bins_per_octave).long()


def estimate_factor(cross_corr: torch.Tensor, bins_per_octave: int = 1920) -> torch.Tensor:
    """Speed factor (N,) read from the position of the peak of each (N, n_bins) cross-correlation."""
    center = (cross_corr.shape[1] - 1) // 2
    k = cross_corr.max(dim=1).indices
    return 2 ** ((k - center) / bins_per_octave)


class RobustDetector(nn.Module):
    """One learned reference fakeprint `weight` (n_bins,), cross-correlated with the input at every lag.

    `forward` takes preprocessed log-frequency fakeprints (N, n_bins) and returns the logits (N,), max of the
    cross-correlation plus `bias`, and the cross-correlation itself (N, n_bins).
    """

    def __init__(self, n_bins: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_bins) * init_std)
        self.bias = nn.Parameter(torch.tensor([0.5]))

    def forward(self, fakeprints: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_bins = fakeprints.shape[1]
        L = 2 * n_bins
        fourier_fakeprints = torch.fft.rfft(fakeprints, L)
        fourier_weights = torch.fft.rfft(self.weight, L)
        cross_corr = torch.fft.irfft(fourier_fakeprints * fourier_weights.conj(), L)
        cross_corr = torch.roll(cross_corr, (n_bins - 1) // 2, dims=-1)
        cross_corr = cross_corr[..., :n_bins]

        logits = cross_corr.max(dim=1).values + self.bias
        return logits, cross_corr


def robust_loss(
    logits: torch.Tensor,
    cross_corr: torch.Tensor,
    labels: torch.Tensor,
    lags: torch.Tensor,
    lamb: float = 0.05,
) -> torch.Tensor:
    """BCE on the logits plus `lamb` times the cross-entropy between the cross-correlation and the expected `lags`.

    The lag term only counts AI tracks (label 1.): a human track has no artifacts to locate.
    """
    ai = labels == 1.0
    ce = 0.0 if not ai.any() else F.cross_entropy(cross_corr[ai], lags[ai])
    return F.binary_cross_entropy_with_logits(logits, labels) + lamb * ce
