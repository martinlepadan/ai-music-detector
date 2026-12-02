import math

import numpy as np
import pytest
import soundfile as sf
import torch

from ai_music_detector.data.clips import SAMPLE_RATE, ClipDataset, cache_clips, cnn_input, load_clip, track_inputs

EXCERPT = round(0.78 * SAMPLE_RATE)


def sine(frequency: float, seconds: float, sample_rate: int = SAMPLE_RATE, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(round(seconds * sample_rate)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def write_wav(path, channels: list[np.ndarray], sample_rate: int = SAMPLE_RATE):
    sf.write(path, np.stack(channels, axis=1), sample_rate, subtype="FLOAT")
    return path


def peak_value(amplitude: float) -> float:
    # a sine of amplitude a under a 2048-point Hann window peaks at a * 2048 / 4 in the STFT
    return (20 * math.log10(amplitude * 512) + 40) / 30


def test_load_clip_is_stereo_at_44_1_khz_and_cut_to_the_duration(tmp_path):
    path = write_wav(tmp_path / "a.wav", [sine(440, 2.0), sine(880, 2.0, amplitude=0.5)])
    clip = load_clip(path, SAMPLE_RATE, seconds=1.5)
    assert clip.shape == (2, round(1.5 * SAMPLE_RATE))
    assert clip.dtype == torch.float32
    assert clip[0].abs().max() > 0.9
    assert clip[1].abs().max() < 0.6


def test_load_clip_duplicates_a_mono_track(tmp_path):
    path = write_wav(tmp_path / "mono.wav", [sine(440, 1.0, 16_000)], 16_000)
    clip = load_clip(path, 16_000, seconds=0.5)
    assert clip.shape == (2, round(0.5 * SAMPLE_RATE))
    assert torch.equal(clip[0], clip[1])


def test_load_clip_through_16_khz_removes_what_is_above_8_khz(tmp_path):
    mix = sine(3000, 1.0) + sine(11000, 1.0)
    path = write_wav(tmp_path / "mix.wav", [mix, mix])
    spectrum = torch.fft.rfft(load_clip(path, 16_000, seconds=1.0)[0]).abs()
    bin_hz = 1.0
    assert spectrum[round(3000 / bin_hz)] > 1000
    assert spectrum[round(11000 / bin_hz)] < 1e-3 * spectrum[round(3000 / bin_hz)]
    # without the detour, both sines are there
    spectrum = torch.fft.rfft(load_clip(path, SAMPLE_RATE, seconds=1.0)[0]).abs()
    assert spectrum[11000] > 1000


def test_load_clip_refuses_a_track_shorter_than_the_duration(tmp_path):
    path = write_wav(tmp_path / "short_track.wav", [sine(440, 1.0), sine(440, 1.0)])
    with pytest.raises(ValueError, match="short_track"):
        load_clip(path, SAMPLE_RATE, seconds=2.0)


def test_cache_clips_stacks_int16_clips(tmp_path):
    paths = [
        write_wav(tmp_path / "half.wav", [sine(440, 1.0, amplitude=0.5), sine(440, 1.0, amplitude=0.5)]),
        write_wav(tmp_path / "loud.wav", [sine(440, 1.0, amplitude=1.5), sine(440, 1.0, amplitude=0.1)]),
    ]
    clips = cache_clips(paths, SAMPLE_RATE, seconds=0.5)
    assert clips.dtype == torch.int16
    assert clips.shape == (2, 2, round(0.5 * SAMPLE_RATE))
    assert clips[0].max().item() == pytest.approx(0.5 * 32767, abs=2)
    # beyond full scale, the samples saturate instead of wrapping around to negative values
    assert clips[1, 0].max().item() == 32767
    assert clips[1, 0].min().item() <= -32767


def test_cnn_input_shape_and_scale():
    excerpt = torch.from_numpy(sine(1000, 0.78))
    spectrogram = cnn_input(excerpt, cutoff_hz=16_000)
    assert spectrogram.shape == (1, 744, 68)
    assert spectrogram.max().item() == pytest.approx(peak_value(1.0), abs=0.05)
    assert spectrogram[0].max(dim=1).values.argmax().item() == round(1000 * 2048 / SAMPLE_RATE)
    assert cnn_input(excerpt, cutoff_hz=8000).shape == (1, 372, 68)


def test_cnn_input_of_silence_is_the_floor():
    assert torch.allclose(cnn_input(torch.zeros(EXCERPT), 16_000), torch.tensor(-2.0))


def int16_clip(left: np.ndarray, right: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([left, right]) * 32767).round().to(torch.int16)


def test_clip_dataset_items():
    clips = torch.stack([int16_clip(sine(500, 2.0), sine(500, 2.0)) for _ in range(3)])
    dataset = ClipDataset(clips, torch.tensor([1.0, 0.0, 1.0]), cutoff_hz=16_000)
    assert len(dataset) == 3
    spectrogram, label = dataset[1]
    assert spectrogram.shape == (1, 744, 68)
    assert label.item() == 0.0


def test_clip_dataset_draws_a_random_excerpt():
    # the same noise on both channels, so that only the position of the excerpt changes the content
    noise = np.random.default_rng(0).standard_normal(2 * SAMPLE_RATE).astype(np.float32) * 0.1
    dataset = ClipDataset(int16_clip(noise, noise)[None], torch.ones(1), cutoff_hz=16_000)
    torch.manual_seed(0)
    first, _ = dataset[0]
    second, _ = dataset[0]
    # the gain only adds a constant in dB: remove it to compare the content
    assert not torch.allclose(first - first.mean(), second - second.mean(), atol=0.05)


def test_clip_dataset_gain_is_between_half_and_full():
    dataset = ClipDataset(int16_clip(sine(1000, 2.0), sine(1000, 2.0))[None], torch.ones(1), cutoff_hz=16_000)
    torch.manual_seed(0)
    peaks = torch.tensor([dataset[0][0].max().item() for _ in range(200)])
    assert peaks.max() <= peak_value(1.0) + 0.05
    assert peaks.min() >= peak_value(0.5) - 0.05
    assert peaks.max() - peaks.min() > 0.8 * (peak_value(1.0) - peak_value(0.5))


def test_clip_dataset_mixes_the_channels_at_random():
    # left at 1 kHz, right at 5 kHz: the gain moves both peaks together, the mix moves them apart
    dataset = ClipDataset(int16_clip(sine(1000, 2.0), sine(5000, 2.0))[None], torch.ones(1), cutoff_hz=16_000)
    left_bin, right_bin = round(1000 * 2048 / SAMPLE_RATE), round(5000 * 2048 / SAMPLE_RATE)
    torch.manual_seed(0)
    gaps = []
    for _ in range(100):
        frame_max = dataset[0][0][0].max(dim=1).values
        gaps.append((frame_max[left_bin] - frame_max[right_bin]).item())
    assert min(gaps) < -0.2
    assert max(gaps) > 0.2


def test_track_inputs_are_evenly_spaced_and_cover_the_ends():
    clip = np.zeros((2, 3 * SAMPLE_RATE), dtype=np.float32)
    clip[:, -EXCERPT:] = sine(1000, 0.78)
    inputs = track_inputs(int16_clip(*clip), cutoff_hz=16_000, n_excerpts=5)
    assert inputs.shape == (5, 1, 744, 68)
    assert torch.allclose(inputs[0], torch.tensor(-2.0))
    assert inputs[-1].max().item() == pytest.approx(peak_value(1.0), abs=0.05)


def test_track_inputs_average_the_channels_and_are_deterministic():
    clip = int16_clip(sine(1000, 2.0), np.zeros(2 * SAMPLE_RATE, dtype=np.float32))
    inputs = track_inputs(clip, cutoff_hz=16_000)
    assert inputs.shape == (8, 1, 744, 68)
    assert inputs.max().item() == pytest.approx(peak_value(0.5), abs=0.05)
    assert torch.equal(inputs, track_inputs(clip, cutoff_hz=16_000))
