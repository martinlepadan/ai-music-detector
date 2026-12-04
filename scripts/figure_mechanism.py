"""Figure 1 of the README: why a speed change breaks the 2025 detector and not the 2026 one.

uv run scripts/figure_mechanism.py
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ai_music_detector.attacks.speed import change_speed
from ai_music_detector.data.authors import BANDS
from ai_music_detector.data.splits import AI_AUDIO, split_paths
from ai_music_detector.dsp.audio import load_audio
from ai_music_detector.dsp.fakeprint import average_spectrum_db, fakeprint
from ai_music_detector.models.robust import log_band
from ai_music_detector.paths import FIGURES_DIR, FMA_DIR


def test_tracks(ai_source: str) -> tuple[list[Path], list[Path]]:
    """The AI test tracks of `ai_source` and as many FMA test tracks, in `split_paths` order."""
    table, root, where = AI_AUDIO[ai_source]
    ai_paths = split_paths(table, root, "test", where)
    human_paths = split_paths("fma_small.csv", FMA_DIR, "test", n_tracks=len(ai_paths))
    return ai_paths, human_paths


def track_fakeprint(path: Path, sample_rate: int, factor: float = 1.0) -> torch.Tensor:
    """Full-spectrum fakeprint (n_fft // 2 + 1,) of the first 30 s of a track, mono, sped up by `factor`."""
    min_db = -50 if sample_rate == 16_000 else None
    waveform = load_audio(path, sample_rate).mean(dim=0)[: 30 * sample_rate]
    waveform = change_speed(waveform, factor)
    return fakeprint(average_spectrum_db(waveform, min_db=min_db))


def mean_fakeprint(paths: list[Path], sample_rate: int, factor: float = 1.0) -> torch.Tensor:
    # The peaks of the music fall at different bins from one track to the next and average out; those of the
    # decoder fall at the same bins and stay.
    return torch.stack([track_fakeprint(path, sample_rate, factor) for path in paths]).mean(dim=0)


def linear_frequencies(sample_rate: int, n_fft: int = 16_384) -> torch.Tensor:
    """Frequency in Hz of each bin of a full-spectrum fakeprint, shape (n_fft // 2 + 1,)."""
    return torch.fft.rfftfreq(n_fft, 1 / sample_rate)


def log_frequencies(fmin: float, fmax: float, bins_per_octave: int = 1920) -> torch.Tensor:
    """Frequency in Hz of each bin returned by `log_band` for the same arguments."""
    k = torch.arange(math.ceil(bins_per_octave * math.log2(fmax / fmin)))
    return fmin * 2 ** (k / bins_per_octave)


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def draw_panel(ax: plt.Axes, frequencies: torch.Tensor, curves: dict[str, torch.Tensor], title: str) -> None:
    """One line per (label, fakeprint) of `curves` against `frequencies`, with a legend and the title."""
    for label, y in curves.items():
        ax.plot(frequencies, y, label=label, linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel("dB above the hull")
    ax.legend(loc="upper left", fontsize=8)


def main(ai_source: str = "suno_v5", factor: float = 1.2) -> None:
    ai_paths, human_paths = test_tracks(ai_source)
    sample_rate = 44_100
    _, fmin, fmax = BANDS[ai_source]

    ai = mean_fakeprint(ai_paths, sample_rate)
    human = mean_fakeprint(human_paths, sample_rate)
    ai_fast = mean_fakeprint(ai_paths, sample_rate, factor)

    # On the log axis, x factor moves every peak up by the same number of bins.
    shift = round(1920 * math.log2(factor))
    ai_log = log_band(ai, sample_rate, fmin, fmax)
    ai_fast_log = log_band(ai_fast, sample_rate, fmin, fmax)
    log_freqs = log_frequencies(fmin, fmax)

    freqs = linear_frequencies(sample_rate)
    band = (freqs >= fmin) & (freqs <= fmax)
    freqs, ai, human, ai_fast = freqs[band], ai[band], human[band], ai_fast[band]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    draw_panel(
        axes[0],
        freqs,
        {"human (FMA)": human, f"AI ({ai_source})": ai},
        f"1. Averaged over {len(ai_paths)} test tracks, AI fakeprints keep regular peaks, human ones flatten out",
    )
    offset = 3
    draw_panel(
        axes[1],
        freqs,
        {"AI": ai, f"AI sped up x{factor} (+{offset} dB, for legibility)": ai_fast + offset},
        f"2. Speed x{factor} on a linear axis: the peaks spread apart, the 2025 detector's weights miss them",
    )
    for peak in range(math.ceil(fmin / 200) * 200, fmax + 1, 200):
        axes[1].axvline(peak, color="0.6", linewidth=0.4, alpha=0.5, zorder=0)
    axes[1].text(0.99, 0.95, "grey lines: every 200 Hz", transform=axes[1].transAxes, ha="right", va="top", fontsize=8)

    draw_panel(
        axes[2],
        log_freqs[:-shift],
        {
            "AI": ai_log[:-shift],
            f"AI sped up x{factor}, moved back by {shift} log bins": ai_fast_log[shift:],
        },
        f"3. On a log axis, the same pattern only shifted: correlation {correlation(ai_log, ai_fast_log):.2f} as is, "
        f"{correlation(ai_log[:-shift], ai_fast_log[shift:]):.2f} once moved back (what the 2026 detector finds)",
    )
    axes[2].set_xscale("log")
    ticks = [5000, 6000, 7000, 8000, 10_000, 12_000]
    axes[2].set_xticks(ticks, labels=[str(tick) for tick in ticks])
    axes[2].minorticks_off()
    for ax in axes:
        ax.set_xlabel("frequency (Hz)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fakeprint_mechanism.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
