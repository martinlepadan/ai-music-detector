"""MP3 round trips through libsndfile (LAME), to give human tracks the same codec as the SONICS files."""

import io
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample

from ai_music_detector.dsp.audio import load_audio

# constant bit rate in kbit/s -> libsndfile compression level, measured on FMA at 16 kHz mono
COMPRESSION_LEVELS = {32: 0.85, 40: 0.8}


def mp3_roundtrip(waveform: torch.Tensor, sample_rate: int, kbps: int) -> torch.Tensor:
    """(T,) waveform encoded to MP3 at `kbps` (constant bit rate) and decoded back, same length.

    The encoder adds about 1100 samples of delay at the start; we keep it, as a real file would.
    """
    buffer = io.BytesIO()
    sf.write(
        buffer,
        waveform.numpy(),
        sample_rate,
        format="MP3",
        subtype="MPEG_LAYER_III",
        compression_level=COMPRESSION_LEVELS[kbps],
        bitrate_mode="CONSTANT",
    )
    buffer.seek(0)
    decoded, _ = sf.read(buffer, dtype="float32")
    decoded = np.pad(decoded, (0, max(0, len(waveform) - len(decoded))))
    return torch.from_numpy(decoded[: len(waveform)])


def load_mp3_clip(path: Path, kbps: list[int], seconds: float = 10.0, out_rate: int = 44_100) -> torch.Tensor:
    """Like `load_clip(path, 16_000)`, but mono and through MP3 round trips at 16 kHz, one per entry of `kbps`, in
    order: float32 (2, samples) at `out_rate`, the two channels equal."""
    mono = load_audio(path, 16_000)[:, : round(seconds * 16_000)].mean(dim=0)
    if len(mono) < round(seconds * 16_000):
        raise ValueError(f"{path} is shorter than {seconds} s")
    for rate in kbps:
        mono = mp3_roundtrip(mono, 16_000, rate)
    clip = resample(mono, 16_000, out_rate)
    return clip[: round(seconds * out_rate)].repeat(2, 1)
