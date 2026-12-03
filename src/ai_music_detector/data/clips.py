"""Audio clips for the 2024 CNN: cached once as int16, then cut into random 0.78 s excerpts at each epoch.

Every clip is at 44.1 kHz. A source only available at 16 kHz (SONICS) goes with humans read "through" 16 kHz too, so
that both classes lose the same band above 8 kHz.
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchaudio.functional import resample

from ai_music_detector.dsp.audio import amplitude_spectrogram_db, load_audio, mix_to_mono, random_crop

SAMPLE_RATE = 44_100


def load_clip(path: Path, through_rate: int, seconds: float = 10.0) -> torch.Tensor:
    """The first `seconds` of a track, read at `through_rate`, then resampled to 44.1 kHz: float32 (2, samples),
    a mono track being duplicated on both channels.

    Raises ValueError, naming the file, if the track is shorter than `seconds`.
    """
    waveform = load_audio(path, through_rate)

    length_wf = waveform.shape[1] / through_rate
    if length_wf < seconds:
        raise ValueError(f"The track: {path} is only {round(length_wf, 3)} seconds long")

    sample = waveform[:, : round(seconds * through_rate)]
    if sample.shape[0] == 1:
        sample = sample.repeat(2, 1)

    if through_rate != SAMPLE_RATE:
        sample = resample(sample, through_rate, SAMPLE_RATE)

    return sample[:, : round(seconds * SAMPLE_RATE)]


def cache_clips(paths: list[Path], through_rate: int, seconds: float = 10.0) -> torch.Tensor:
    """`load_clip` of every path, as int16 (N, 2, samples), full scale 32767, saturated beyond."""
    # converted one at a time: a float32 stack of the FMA train set would take about 22 GB
    clips = []
    for path in paths:
        clip = load_clip(path, through_rate, seconds)
        clips.append((clip * 32767).round().clamp(-32768, 32767).to(torch.int16))
    return torch.stack(clips)


def cnn_input(waveform: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
    """CNN input of a (samples,) waveform at 44.1 kHz: amplitude STFT in dB (2048 / 512) up to `cutoff_hz`,
    standardised as (dB + 40) / 30, shape (1, bins, frames).
    """
    spectrogram = amplitude_spectrogram_db(waveform, SAMPLE_RATE, 2048, 512, cutoff_hz)
    return (spectrogram[None] + 40) / 30


class ClipDataset(Dataset):
    """(spectrogram, label) pairs drawn from int16 clips (N, 2, samples): at each access, a random excerpt of
    `excerpt_seconds`, a random mix of the two channels and a random gain between 0.5 and 1.
    """

    def __init__(
        self, clips: torch.Tensor, labels: torch.Tensor, cutoff_hz: float, excerpt_seconds: float = 0.78
    ) -> None:
        self.clips = clips
        self.labels = labels
        self.cutoff_hz = cutoff_hz
        self.excerpt_seconds = excerpt_seconds

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # the global generator, which PyTorch seeds differently in each DataLoader worker
        mono_clips = mix_to_mono(self.clips[index].float() / 32767, generator=torch.default_generator)
        cut_clips = random_crop(mono_clips, SAMPLE_RATE, self.excerpt_seconds)
        augmented_clips = cut_clips * (0.5 + 0.5 * torch.rand(1))
        spectrogram = cnn_input(augmented_clips, self.cutoff_hz)
        return spectrogram, self.labels[index]


def track_inputs(
    clip: torch.Tensor, cutoff_hz: float, n_excerpts: int = 8, excerpt_seconds: float = 0.78
) -> torch.Tensor:
    """`n_excerpts` evenly spaced excerpts of an int16 clip (2, samples), from its start to its end, channels
    averaged, no gain: CNN inputs (n_excerpts, 1, bins, frames).
    """
    excerpt_hz = int(excerpt_seconds * SAMPLE_RATE)
    starts = torch.linspace(0, clip.shape[1] - excerpt_hz, n_excerpts).round().long()
    reshaped_clip = clip.float().mean(dim=0) / 32767
    return torch.stack([cnn_input(reshaped_clip[s : s + excerpt_hz], cutoff_hz) for s in starts])
