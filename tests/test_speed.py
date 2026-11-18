import math
import shutil

import pytest
import torch

from ai_music_detector.attacks.speed import bin_aligned_factors, change_speed, continuous_factors, pitch_shift

SAMPLE_RATE = 16_000


def sine(frequency: float, seconds: float = 2.0, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    t = torch.arange(int(seconds * sample_rate)) / sample_rate
    return torch.sin(2 * math.pi * frequency * t)


def peak_frequency(waveform: torch.Tensor, sample_rate: int = SAMPLE_RATE) -> float:
    spectrum = torch.fft.rfft(waveform * torch.hann_window(len(waveform))).abs()
    return spectrum.argmax().item() * sample_rate / len(waveform)


@pytest.mark.parametrize("factor", [0.7, 1.25, 1.4, 2 ** (370 / 1920)])
def test_change_speed_moves_a_sine_by_the_factor(factor):
    sped_up = change_speed(sine(1000.0), factor)
    # one FFT bin is 1 / 2 s / factor wide: allow one bin
    assert peak_frequency(sped_up) == pytest.approx(1000.0 * factor, abs=factor)


@pytest.mark.parametrize("factor", [0.7, 1.25, 2 ** (-990 / 1920)])
def test_change_speed_divides_the_duration_by_the_factor(factor):
    waveform = sine(440.0, seconds=3.0)
    assert len(change_speed(waveform, factor)) == pytest.approx(len(waveform) / factor, abs=2)


def test_change_speed_by_one_keeps_the_waveform():
    waveform = torch.randn(4000, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(change_speed(waveform, 1.0), waveform, atol=1e-6)


def test_change_speed_works_on_the_last_dimension():
    waveform = torch.stack([sine(500.0), sine(2000.0)])
    sped_up = change_speed(waveform, 1.25)
    assert sped_up.shape == (2, len(change_speed(waveform[0], 1.25)))
    assert peak_frequency(sped_up[1]) == pytest.approx(2500.0, abs=2)


def test_change_speed_respects_max_denominator():
    # with a denominator of at most 10, 1.2345 becomes 11 / 9; with 1000, 458 / 371
    waveform = sine(1000.0, seconds=4.0)
    coarse = change_speed(waveform, 1.2345, max_denominator=10)
    assert len(coarse) == pytest.approx(len(waveform) * 9 / 11, abs=2)
    fine = change_speed(waveform, 1.2345)
    assert len(fine) == pytest.approx(len(waveform) / 1.2345, abs=2)


def test_bin_aligned_factors_are_whole_shifts_on_the_grid():
    factors = bin_aligned_factors(5000, generator=torch.Generator().manual_seed(0))
    shifts = torch.log2(factors) * 1920
    assert factors.shape == (5000,)
    assert torch.allclose(shifts, shifts.round(), atol=1e-3)
    assert (shifts.round() % 10 == 0).all()
    assert shifts.min().round() == -990
    assert shifts.max().round() == 990
    # 199 possible shifts, all drawn with the same probability
    assert shifts.round().unique().numel() == 199


def test_bin_aligned_factors_follow_the_arguments():
    generator = torch.Generator().manual_seed(0)
    factors = bin_aligned_factors(2000, max_shift=48, step=12, bins_per_octave=24, generator=generator)
    shifts = (torch.log2(factors) * 24).round()
    assert set(shifts.unique().tolist()) == {-48.0, -36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0, 48.0}
    # with 24 bins per octave, a shift of 24 is an octave: factor 2
    assert factors.max() == pytest.approx(4.0)


def test_bin_aligned_factors_are_reproducible():
    first = bin_aligned_factors(100, generator=torch.Generator().manual_seed(3))
    again = bin_aligned_factors(100, generator=torch.Generator().manual_seed(3))
    other = bin_aligned_factors(100, generator=torch.Generator().manual_seed(4))
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_continuous_factors_are_uniform_in_the_range():
    factors = continuous_factors(20_000, generator=torch.Generator().manual_seed(0))
    assert factors.shape == (20_000,)
    assert factors.min() >= 0.7
    assert factors.max() <= 1.4
    # uniform in the factor, not in its logarithm: the median is the middle of the range
    assert factors.median() == pytest.approx(1.05, abs=0.01)
    shifts = torch.log2(factors) * 1920
    assert (shifts - shifts.round()).abs().mean() > 0.2


def test_continuous_factors_follow_the_arguments_and_the_generator():
    factors = continuous_factors(1000, low=0.5, high=2.0, generator=torch.Generator().manual_seed(1))
    assert factors.min() >= 0.5
    assert factors.max() <= 2.0
    assert factors.max() > 1.9
    again = continuous_factors(1000, low=0.5, high=2.0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(factors, again)


needs_rubberband = pytest.mark.skipif(shutil.which("rubberband") is None, reason="rubberband-cli not installed")


@needs_rubberband
@pytest.mark.parametrize("factor", [0.8, 1.25])
def test_pitch_shift_moves_a_sine_and_keeps_the_duration(factor):
    waveform = sine(1000.0)
    shifted = pitch_shift(waveform, SAMPLE_RATE, factor)
    assert shifted.shape == waveform.shape
    assert shifted.dtype == waveform.dtype
    assert peak_frequency(shifted) == pytest.approx(1000.0 * factor, rel=0.01)


@needs_rubberband
def test_pitch_shift_by_one_keeps_the_frequency():
    shifted = pitch_shift(sine(1000.0), SAMPLE_RATE, 1.0)
    assert peak_frequency(shifted) == pytest.approx(1000.0, abs=1)
