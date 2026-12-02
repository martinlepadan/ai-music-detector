import math

import torch

from ai_music_detector.dsp.mp3 import mp3_roundtrip


def test_mp3_roundtrip_keeps_the_length_and_a_low_tone():
    t = torch.arange(16_000 * 3) / 16_000
    tone = 0.5 * torch.sin(2 * math.pi * 440 * t)
    decoded = mp3_roundtrip(tone, 16_000, 40)
    assert decoded.shape == tone.shape
    spectrum = torch.fft.rfft(decoded[16_000:]).abs()
    assert spectrum.argmax().item() == 440 * 2


def test_mp3_roundtrip_at_16_khz_cuts_the_top_of_the_band_like_sonics():
    # white noise has 1/8 of its energy in each eighth of the band; LAME low-passes around 7 kHz at these rates
    noise = torch.randn(16_000 * 3, generator=torch.Generator().manual_seed(0)) * 0.1
    for kbps in (32, 40):
        power = torch.fft.rfft(mp3_roundtrip(noise, 16_000, kbps)).abs().pow(2)
        assert power[len(power) * 7 // 8 :].sum() / power.sum() < 0.05
