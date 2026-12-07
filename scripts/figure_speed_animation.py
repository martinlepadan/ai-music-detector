"""Animated header of the README: the regular peaks of Suno v5 under a speed sweep, on a linear and a log axis."""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from figure_mechanism import linear_frequencies, mean_fakeprint, test_tracks
from matplotlib.animation import FuncAnimation, PillowWriter

from ai_music_detector.paths import FIGURES_DIR


def peak_heights(fakeprint: torch.Tensor, frequencies: torch.Tensor, peaks: np.ndarray) -> np.ndarray:
    """Highest value of `fakeprint` within 10 Hz of each frequency of `peaks`."""
    return np.array([fakeprint[(frequencies - peak).abs() <= 10].max().item() for peak in peaks])


def gap_arrow(ax: plt.Axes, span: tuple[float, float], y: float, text: str, color: str) -> list:
    """A double arrow over the frequencies `span` at height `y`, with `text` above it."""
    low, high = span
    arrow = ax.annotate("", (low, y), (high, y), arrowprops={"arrowstyle": "<->", "color": color, "linewidth": 1.2})
    label = ax.text(math.sqrt(low * high), y * 1.04, text, color=color, ha="center", va="bottom", fontsize=8)
    return [arrow, label]


def main(ai_source: str = "suno_v5", tracked: tuple[int, int] = (6000, 11_000)) -> None:
    sample_rate = 44_100
    ai_paths, _ = test_tracks(ai_source)
    ai = mean_fakeprint(ai_paths, sample_rate)
    peaks = np.arange(5000, 12_001, 200)
    heights = peak_heights(ai, linear_frequencies(sample_rate), peaks)
    low, high = tracked
    is_tracked = np.isin(peaks, tracked)
    top = heights.max()

    pause = 7
    factors = np.concatenate(
        [
            np.full(pause, 1.0),
            np.linspace(1.0, 1.4, 16),
            np.full(pause, 1.4),
            np.linspace(1.4, 0.7, 32),
            np.full(pause, 0.7),
            np.linspace(0.7, 1.0, 14),
        ]
    )

    fig, (ax_lin, ax_log, ax_back) = plt.subplots(3, 1, figsize=(8, 6))
    for ax in (ax_lin, ax_log, ax_back):
        ax.vlines(peaks, 0, heights, color="0.75", linewidth=1.5)
        ax.vlines(peaks[is_tracked], 0, heights[is_tracked], color="0.5", linewidth=4)
        ax.set_ylim(0, top * 1.5)
        ax.set_xlim(3300, 17_200)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    ticks = [4000, 6000, 8000, 11_000, 16_000]
    for ax in (ax_log, ax_back):
        ax.set_xscale("log")
        ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
        ax.minorticks_off()
    ax_back.set_xlabel("frequency (Hz)")
    for ax in (ax_lin, ax_log):
        gap_arrow(ax, (low, high), top * 1.08, "", "0.6")
    ax_log.set_title("2. log axis: all the peaks slide together, the gap stays the same", loc="left", fontsize=9)
    fig.suptitle(f"The {ai_source} peaks every 200 Hz: grey at normal speed, orange with a speed change", fontsize=10)
    fig.tight_layout(h_pad=2.5, rect=(0, 0, 1, 0.97))
    moving = []

    def draw(factor: float) -> None:
        for artist in moving:
            artist.remove()
        moving.clear()
        for ax, positions in ((ax_lin, peaks * factor), (ax_log, peaks * factor), (ax_back, peaks)):
            moving.append(ax.vlines(positions, 0, heights, color="tab:orange", linewidth=1.2))
            moving.append(ax.vlines(positions[is_tracked], 0, heights[is_tracked], color="tab:orange", linewidth=3))
        span = (low * factor, high * factor)
        moving.extend(gap_arrow(ax_lin, span, top * 1.2, f"{(high - low) * factor:.0f} Hz", "tab:orange"))
        bins = round(1920 * math.log2(high / low))
        moving.extend(gap_arrow(ax_log, span, top * 1.2, f"always {bins} bins", "tab:orange"))
        ax_lin.set_title(
            f"1. speed {factor:.2f}x, linear axis: the gap changes with the speed ({high - low} Hz in grey)",
            loc="left",
            fontsize=9,
        )
        ax_back.set_title(
            f"3. log axis, slid back by {abs(round(1920 * math.log2(factor)))} bins: every peak is back in place",
            loc="left",
            fontsize=9,
        )

    animation = FuncAnimation(fig, draw, frames=factors, interval=80)
    animation.save(FIGURES_DIR / "speed_sweep.gif", writer=PillowWriter(fps=8), dpi=80)


if __name__ == "__main__":
    main()
