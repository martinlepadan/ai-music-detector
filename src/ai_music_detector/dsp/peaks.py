import math

import torch


def decoder_peak_frequencies(output_rate: float, strides: list[int]) -> torch.Tensor:
    """Where a stack of transposed convolutions with these strides leaves spectral peaks.

    Every multiple of output_rate / prod(strides), from 0 Hz up to the Nyquist frequency output_rate / 2 included.
    """
    prod_stride = math.prod(strides)
    bound = prod_stride // 2
    f0 = output_rate / prod_stride

    n = torch.arange(bound + 1)
    return n * f0


def frequency_to_bin(frequencies: torch.Tensor, sample_rate: float, n_fft: int) -> torch.Tensor:
    """Index (long) of the STFT bin nearest to each frequency."""
    return torch.round(frequencies * n_fft / sample_rate).long()


def peak_contrast(spectrum: torch.Tensor, peak_bins: torch.Tensor) -> float:
    """Mean of `spectrum` at `peak_bins`, minus its mean over the other bins between the lowest and highest peak bin."""
    is_peaks = torch.zeros_like(spectrum, dtype=torch.bool)
    is_peaks[peak_bins] = True
    lo, hi = int(peak_bins.min()), int(peak_bins.max())

    peaks_mean = spectrum[is_peaks].mean().item()
    pos = torch.arange(len(spectrum))
    between_mean = spectrum[(pos >= lo) & (pos <= hi) & ~is_peaks].mean().item()

    return peaks_mean - between_mean
