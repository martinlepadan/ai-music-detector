import math

import numpy as np
import pytest
import soundfile as sf
import torch

from ai_music_detector.dsp.audio import (
    amplitude_spectrogram_db,
    load_audio,
    mix_to_mono,
    normalize_peak,
    random_crop,
)

SR = 44_100


def sine(freq: float, seconds: float, sample_rate: int = SR, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def stereo_wav_22k(tmp_path):
    path = tmp_path / "stereo_22k.wav"
    left, right = sine(440, 1.0, 22_050), sine(880, 1.0, 22_050, amplitude=0.5)
    sf.write(path, np.stack([left, right], axis=1), 22_050)
    return path


def test_load_audio_shape_dtype_and_resampling(stereo_wav_22k):
    waveform = load_audio(stereo_wav_22k, SR)
    assert waveform.dtype == torch.float32
    assert waveform.shape == (2, SR)


def test_load_audio_keeps_channel_order(stereo_wav_22k):
    waveform = load_audio(stereo_wav_22k, sample_rate=22_050)
    assert waveform[0].abs().max() > 0.9
    assert waveform[1].abs().max() < 0.6


def test_load_audio_reads_mp3(tmp_path):
    path = tmp_path / "mono.mp3"
    sf.write(path, sine(1000, 1.0), SR, format="MP3")
    waveform = load_audio(path, SR)
    assert waveform.shape[0] == 1
    # mp3 decoders add a little padding at the edges
    assert abs(waveform.shape[1] - SR) < 3000


def test_mix_to_mono_averages_channels():
    waveform = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    assert torch.equal(mix_to_mono(waveform), torch.tensor([2.0, 2.0, 2.0]))


def test_mix_to_mono_accepts_mono_input():
    waveform = torch.tensor([[0.1, -0.2, 0.3]])
    assert torch.allclose(mix_to_mono(waveform), waveform[0])
    assert torch.allclose(mix_to_mono(waveform, torch.Generator().manual_seed(0)), waveform[0])


def test_random_mono_mix_is_a_convex_combination():
    left, right = torch.zeros(100), torch.ones(100)
    mono = mix_to_mono(torch.stack([left, right]), torch.Generator().manual_seed(0))
    assert mono.shape == (100,)
    # α·0 + (1 - α)·1 is the same constant everywhere, strictly between 0 and 1
    assert torch.allclose(mono, mono[0].expand(100))
    assert 0 < mono[0] < 1


def test_random_mono_mix_is_reproducible_and_random():
    waveform = torch.randn(2, 1000, generator=torch.Generator().manual_seed(1))
    a = mix_to_mono(waveform, torch.Generator().manual_seed(42))
    b = mix_to_mono(waveform, torch.Generator().manual_seed(42))
    c = mix_to_mono(waveform, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


def test_random_crop_is_a_contiguous_slice():
    waveform = torch.arange(10_000, dtype=torch.float32)
    crop = random_crop(waveform, sample_rate=1, sample_duration=35, generator=torch.Generator().manual_seed(0))
    assert crop.shape == (35,)
    assert torch.equal(crop, waveform[int(crop[0]) : int(crop[0]) + 35])


def test_random_crop_covers_the_whole_waveform():
    waveform = torch.arange(10, dtype=torch.float32)
    generator = torch.Generator().manual_seed(0)
    starts = {int(random_crop(waveform, 1, 8, generator)[0]) for _ in range(200)}
    assert starts == {0, 1, 2}


def test_random_crop_of_exact_length_returns_everything():
    waveform = torch.arange(50, dtype=torch.float32)
    assert torch.equal(random_crop(waveform, 1, 50), waveform)


def test_random_crop_length_in_samples():
    assert random_crop(torch.zeros(SR), SR, 0.8).shape == (35_280,)
    assert random_crop(torch.zeros(SR), SR, 0.7).shape == (30_870,)


def test_random_crop_rejects_short_waveforms():
    with pytest.raises(ValueError):
        random_crop(torch.zeros(100), 1, 101)


def test_normalize_peak():
    waveform = torch.tensor([0.1, -0.4, 0.2])
    normalized = normalize_peak(waveform)
    assert torch.allclose(normalized, torch.tensor([0.25, -1.0, 0.5]))


def test_normalize_peak_leaves_silence_alone():
    silence = torch.zeros(10)
    assert torch.equal(normalize_peak(silence), silence)


def test_spectrogram_shape_for_a_paper_excerpt():
    excerpt = torch.zeros(35_280)
    spec = amplitude_spectrogram_db(excerpt, SR)
    assert spec.shape == (372, 138)


def test_spectrogram_peak_is_at_the_sine_frequency():
    spec = amplitude_spectrogram_db(torch.from_numpy(sine(1000, 0.8)), SR)
    # the first and last frames overlap the reflect padding added by center=True
    peak_bins = spec[:, 2:-2].argmax(dim=0)
    assert (peak_bins == round(1000 * 1024 / SR)).all()


def test_spectrogram_is_in_db():
    spec = amplitude_spectrogram_db(torch.from_numpy(sine(1000, 0.8)), SR)
    # Hann window, no normalization: a unit sine peaks around n_fft / 4
    assert spec.max() == pytest.approx(20 * math.log10(1024 / 4), abs=1.5)


def test_spectrogram_floor_is_minus_100_db():
    spec = amplitude_spectrogram_db(torch.zeros(35_280), SR)
    assert torch.allclose(spec, torch.full_like(spec, -100.0))


def test_spectrogram_drops_frequencies_above_cutoff():
    spec = amplitude_spectrogram_db(torch.from_numpy(sine(19_000, 0.8)), SR)
    assert spec[:, 2:-2].max() < -60


def test_spectrogram_cutoff_follows_parameters():
    spec = amplitude_spectrogram_db(torch.zeros(16_000), sample_rate=16_000, n_fft=512, hop_length=128, cutoff_hz=4_000)
    assert spec.shape == (129, 126)
