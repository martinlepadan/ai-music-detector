import pytest
import torch

from ai_music_detector.dsp.peaks import decoder_peak_frequencies, frequency_to_bin, peak_contrast


def test_encodec_has_161_peaks_every_75_hz():
    freqs = decoder_peak_frequencies(24_000, [2, 4, 5, 8])
    assert freqs.shape == (161,)
    assert freqs[0] == 0
    assert freqs[-1] == pytest.approx(12_000)
    assert torch.allclose(freqs.diff(), torch.full((160,), 75.0))


def test_stride_order_does_not_matter():
    decoder_order = decoder_peak_frequencies(24_000, [8, 5, 4, 2])
    assert torch.allclose(decoder_order, decoder_peak_frequencies(24_000, [2, 4, 5, 8]))


def test_small_decoder_peaks():
    assert torch.allclose(decoder_peak_frequencies(16_000, [4, 2]), torch.tensor([0.0, 2000, 4000, 6000, 8000]))


def test_odd_total_stride_stops_below_nyquist():
    # 3000 / 3 = 1000 Hz between peaks, and Nyquist is 1500 Hz
    assert torch.allclose(decoder_peak_frequencies(3_000, [3]), torch.tensor([0.0, 1000]))


def test_frequency_to_bin_rounds_to_nearest():
    bins = frequency_to_bin(torch.tensor([0.0, 75.0, 12_000.0]), sample_rate=24_000, n_fft=16_384)
    assert bins.dtype == torch.long
    # 75 * 16384 / 24000 = 51.2
    assert bins.tolist() == [0, 51, 8192]


def test_peak_contrast_compares_peaks_to_the_bins_between_them():
    spectrum = torch.zeros(20)
    spectrum[[2, 6, 10]] = 1.0
    # bins outside [2, 10] are ignored
    spectrum[0] = 100.0
    spectrum[15] = -100.0
    assert peak_contrast(spectrum, torch.tensor([2, 6, 10])) == pytest.approx(1.0)


def test_peak_contrast_uses_bin_positions_and_leaves_peaks_out_of_the_baseline():
    spectrum = torch.zeros(20)
    spectrum[7:10] = 2.0
    spectrum[[2, 6, 10]] = torch.tensor([3.0, 5.0, 4.0])
    spectrum[15] = 50.0
    # peaks: mean 4. Between bins 2 and 10 without the peaks: 3, 4, 5 at 0 and 7, 8, 9 at 2, mean 1
    assert peak_contrast(spectrum, torch.tensor([2, 6, 10])) == pytest.approx(3.0)


def test_peak_contrast_is_zero_on_a_flat_spectrum():
    assert peak_contrast(torch.full((50,), -30.0), torch.tensor([5, 25, 45])) == pytest.approx(0.0)
