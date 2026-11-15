import numpy as np
import torch


def average_spectrum_db(waveform: torch.Tensor, n_fft: int = 16_384, min_db: float | None = None) -> torch.Tensor:
    """Amplitude STFT in dB of a (samples,) waveform, averaged over frames: shape (n_fft // 2 + 1,).

    Hann window, hop n_fft // 2, no padding at the edges. Amplitudes are floored at 1e-5 (-100 dB) before the log;
    `min_db` raises the floor of each frame, before averaging.
    """
    window = torch.hann_window(n_fft, device=waveform.device)
    hop_length = n_fft // 2
    spec = torch.stft(
        waveform, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True, center=False
    ).abs()
    spec_db = 20 * torch.log10(spec.clamp(min=1e-5))

    if min_db is not None:
        spec_db = spec_db.clamp(min=min_db)

    return spec_db.mean(dim=1)


def crop_band(spectrum: torch.Tensor, sample_rate: float, fmin: float, fmax: float) -> torch.Tensor:
    """The bins of a (..., n_fft // 2 + 1) spectrum, or batch of spectra, whose frequency lies in [fmin, fmax]."""
    n_fft = (spectrum.shape[-1] - 1) * 2
    f = torch.fft.rfftfreq(n_fft, d=1 / sample_rate)
    mask = (f >= fmin) & (f <= fmax)
    return spectrum[..., mask]


def lower_hull(spectrum: torch.Tensor, area: int = 20) -> torch.Tensor:
    """Baseline under the peaks of a 1D spectrum, same shape.

    The minimum of every window of `area` consecutive bins is an anchor, and so are the first and last bins.
    The baseline interpolates linearly between anchors.
    """
    size = spectrum.shape[0]
    pos = spectrum.unfold(0, area, 1).argmin(dim=1)
    idx = torch.unique(pos + torch.arange(len(pos)))

    xp = torch.cat([torch.tensor([0]), idx, torch.tensor([size - 1])]).numpy()
    fp = spectrum[xp].numpy()

    interpolation = np.interp(np.arange(size), xp, fp)

    return torch.from_numpy(interpolation).to(spectrum.dtype)


def fakeprint(spectrum: torch.Tensor, area: int = 20) -> torch.Tensor:
    """What sticks out of the lower hull, clamped at 0: the peaks of the spectrum with the music's slope removed."""
    return (spectrum - lower_hull(spectrum, area)).clamp(min=0)
