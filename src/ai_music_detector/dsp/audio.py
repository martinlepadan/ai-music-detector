from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def load_audio(path: Path, sample_rate: int) -> torch.Tensor:
    """Read a WAV, MP3 or FLAC file as a float32 tensor of shape (channels, samples), resampled to `sample_rate`."""
    samples, file_rate = sf.read(path, dtype="float32", always_2d=True)
    transposed_samples = samples.T.copy()
    waveform = torch.from_numpy(transposed_samples)

    if file_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_freq=file_rate, new_freq=sample_rate)

    return waveform


def mix_to_mono(waveform: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """(channels, samples) -> (samples,).

    Without a generator, the channels are averaged. With one, a stereo input is mixed as α·L + (1 - α)·R
    with α ~ U(0, 1) drawn from it (the paper's random mono mix).
    """
    if waveform.shape[0] == 1:
        return waveform[0]

    if generator is not None:
        alpha = torch.rand(1, generator=generator)
        mono_audio = alpha * waveform[0] + (1 - alpha) * waveform[1, :]

    else:
        mono_audio = waveform.mean(dim=0)

    return mono_audio


def random_crop(
    waveform: torch.Tensor,
    sample_rate: int,
    sample_duration: float = 0.8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """A contiguous excerpt of `sample_duration * sample_rate` samples from a (samples,) waveform,
       starting at a uniform random offset.

    Raises ValueError if the waveform is shorter than `sample_duration * sample_rate`.
    """
    num_samples = round(sample_duration * sample_rate)
    n = waveform.shape[0]
    if num_samples > n:
        raise ValueError(f"waveform has {n} samples, cannot crop {num_samples}")

    offset = torch.randint(0, n - num_samples + 1, (1,), generator=generator).item()

    return waveform[offset : offset + num_samples]


def normalize_peak(waveform: torch.Tensor) -> torch.Tensor:
    """Scale so that the largest absolute sample is 1. A silent waveform is returned unchanged."""
    max_waveform = waveform.abs().max()
    return waveform / max_waveform if max_waveform != 0 else waveform


def amplitude_spectrogram_db(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    cutoff_hz: float = 16_000,
) -> torch.Tensor:
    """Amplitude STFT (Hann window, centered frames) in dB of a (samples,) waveform, floored at -100 dB.

    Only the frequency bins at or below `cutoff_hz` are kept: shape (bins, frames).
    """
    window = torch.hann_window(n_fft, device=waveform.device)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    ).abs()
    last_bin = int(cutoff_hz * n_fft / sample_rate)
    cut_spec = spec[: last_bin + 1]

    return 20 * torch.log10(cut_spec.clamp(min=1e-5))
