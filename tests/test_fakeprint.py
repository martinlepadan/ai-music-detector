import math

import pytest
import torch

from ai_music_detector.dsp.fakeprint import average_spectrum_db, crop_band, fakeprint, lower_hull
from ai_music_detector.dsp.peaks import decoder_peak_frequencies, frequency_to_bin, peak_contrast

N_FFT = 16_384


def test_average_spectrum_shape():
    assert average_spectrum_db(torch.zeros(3 * N_FFT)).shape == (N_FFT // 2 + 1,)


def test_average_spectrum_needs_one_full_frame():
    # no padding at the edges: shorter than n_fft means no frame at all
    with pytest.raises(RuntimeError):
        average_spectrum_db(torch.zeros(N_FFT - 1))


def test_average_spectrum_of_a_sine_peaks_at_its_bin():
    sample_rate = 44_100
    t = torch.arange(4 * N_FFT, dtype=torch.float64) / sample_rate
    # a frequency that falls exactly on bin 1000
    sine = torch.sin(2 * torch.pi * (1000 * sample_rate / N_FFT) * t).float()
    spectrum = average_spectrum_db(sine)
    assert spectrum.argmax() == 1000
    # Hann window, no normalization: a unit sine centered on a bin gives n_fft / 4
    assert spectrum[1000] == pytest.approx(20 * math.log10(N_FFT / 4), abs=0.1)


def test_average_spectrum_floors():
    silence = torch.zeros(2 * N_FFT)
    assert torch.allclose(average_spectrum_db(silence), torch.full((N_FFT // 2 + 1,), -100.0))
    assert torch.allclose(average_spectrum_db(silence, min_db=-50), torch.full((N_FFT // 2 + 1,), -50.0))


def test_average_spectrum_respects_n_fft():
    assert average_spectrum_db(torch.zeros(4096), n_fft=1024).shape == (513,)


def test_crop_band_keeps_the_bins_inside_the_band():
    # with sample_rate == n_fft, bin k is exactly k Hz
    # values are -bin, so the bins kept can be read back from the output
    spectrum = -torch.arange(N_FFT // 2 + 1, dtype=torch.float32)
    band = crop_band(spectrum, sample_rate=N_FFT, fmin=5000, fmax=6000)
    assert torch.equal(band, -torch.arange(5000, 6001, dtype=torch.float32))


def test_crop_band_at_44_1_khz():
    spectrum = -torch.arange(N_FFT // 2 + 1, dtype=torch.float32)
    band = crop_band(spectrum, sample_rate=44_100, fmin=5000, fmax=16_000)
    # bins 1858 (5000.6 Hz) to 5944 (15999.5 Hz)
    assert band.shape == (5944 - 1858 + 1,)
    assert band[0] == -1858
    assert band[-1] == -5944


def test_crop_band_works_on_a_batch_of_spectra():
    spectra = torch.randn(3, N_FFT // 2 + 1)
    band = crop_band(spectra, sample_rate=16_000, fmin=1000, fmax=7000)
    assert band.shape[0] == 3
    for spectrum, cropped in zip(spectra, band, strict=True):
        assert torch.equal(crop_band(spectrum, sample_rate=16_000, fmin=1000, fmax=7000), cropped)


def test_lower_hull_of_a_line_is_the_line():
    line = 0.5 * torch.arange(100, dtype=torch.float32) - 3
    assert torch.allclose(lower_hull(line), line, atol=1e-5)


def test_lower_hull_ignores_narrow_peaks():
    line = -0.1 * torch.arange(200, dtype=torch.float32)
    spiky = line.clone()
    spiky[5::10] += 4.0
    assert torch.allclose(lower_hull(spiky), line, atol=1e-5)


def test_lower_hull_always_keeps_both_ends():
    spectrum = torch.zeros(60)
    spectrum[0] = 10.0
    spectrum[-1] = 7.0
    hull = lower_hull(spectrum)
    assert hull[0] == pytest.approx(10.0)
    assert hull[-1] == pytest.approx(7.0)


def test_lower_hull_follows_area():
    # a 5-bin bump is ignored with area=20 but not with area=3
    spectrum = torch.zeros(100)
    spectrum[40:45] = 2.0
    assert torch.allclose(lower_hull(spectrum, area=20), torch.zeros(100), atol=1e-5)
    assert lower_hull(spectrum, area=3)[42] == pytest.approx(2.0)


def test_fakeprint_keeps_only_what_sticks_out():
    line = -0.1 * torch.arange(200, dtype=torch.float32)
    spiky = line.clone()
    spiky[5::10] += 4.0
    print_ = fakeprint(spiky)
    assert (print_ >= 0).all()
    assert torch.allclose(print_[5::10], torch.full((20,), 4.0), atol=1e-4)
    mask = torch.ones(200, dtype=torch.bool)
    mask[5::10] = False
    assert torch.allclose(print_[mask], torch.zeros(180), atol=1e-4)


@pytest.fixture(scope="module")
def toy_decoder_output():
    # latents at 2000 Hz, upsampled ×4 then ×2 to 16 kHz: peaks every 2000 Hz
    torch.manual_seed(0)
    decoder = torch.nn.Sequential(
        torch.nn.ConvTranspose1d(4, 4, kernel_size=8, stride=4, padding=2),
        torch.nn.ReLU(),
        torch.nn.ConvTranspose1d(4, 1, kernel_size=4, stride=2, padding=1),
    )
    with torch.no_grad():
        return decoder(torch.randn(1, 4, 10_000))[0, 0]


def test_toy_decoder_peaks_show_up_in_the_fakeprint(toy_decoder_output):
    print_ = fakeprint(average_spectrum_db(toy_decoder_output))
    # 0 Hz and Nyquist are the ends of the spectrum: the hull sticks to them
    peak_bins = frequency_to_bin(decoder_peak_frequencies(16_000, [4, 2]), 16_000, N_FFT)[1:-1]
    assert peak_contrast(print_, peak_bins) > 5


def test_noise_has_no_peaks():
    torch.manual_seed(0)
    print_ = fakeprint(average_spectrum_db(torch.randn(80_000)))
    peak_bins = frequency_to_bin(decoder_peak_frequencies(16_000, [4, 2]), 16_000, N_FFT)[1:-1]
    assert abs(peak_contrast(print_, peak_bins)) < 2
