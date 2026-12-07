"""Figure 3 of the README: each detector on our own test audio, clean, sped up and pitch shifted."""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from ai_music_detector.paths import FIGURES_DIR, ROOT

DETECTORS = {
    "linear noattack": "Linear 2025\ntrained clean",
    "linear attack": "Linear 2025\ntrained with speed",
    "robust noattack": "Robust 2026\ntrained clean",
    "robust attack": "Robust 2026\ntrained with speed",
    "authors robust noattack": "Robust 2026, authors'\ntrained clean",
    "authors robust attack": "Robust 2026, authors'\ntrained with speed",
    "cnn": "CNN 2024",
}
SOURCES = {"suno_v3_5": "Suno v3.5", "udio_v120": "Udio", "suno_v5": "Suno v5"}
METRIC = re.compile(r"(AUC|F1|Prec\.) ([\d.]+) \[([\d.]+), ([\d.]+)\]")


def parse_line(line: str) -> list[dict]:
    """The rows of one line of evaluate_audio.py, one per metric:
    {"source", "kind", "detector", "metric", "value", "low", "high"}.
    """
    source, kind, rest = line.split(maxsplit=2)
    detector = rest[: rest.index("AUC")].strip()
    return [
        {"source": source, "kind": kind, "detector": detector, "metric": metric}
        | {"value": float(value), "low": float(low), "high": float(high)}
        for metric, value, low, high in METRIC.findall(rest)
    ]


def read_results(path: Path) -> pl.DataFrame:
    """Every line of `path` as a long table: source, kind, detector, metric, value, low, high."""
    lines = path.read_text().splitlines()
    return pl.DataFrame([row for line in lines if line.strip() for row in parse_line(line)])


def draw_source(ax: plt.Axes, results: pl.DataFrame, ai_source: str, metric: str) -> None:
    """The bars of `metric` for `ai_source`: detectors on the x axis, one bar per kind, intervals as error bars."""
    width = 0.27
    for i, kind in enumerate(("clean", "speed", "pitch")):
        rows = results.filter(source=ai_source, metric=metric, kind=kind)
        rows = rows.join(pl.DataFrame({"detector": list(DETECTORS), "x": range(len(DETECTORS))}), on="detector")
        rows = rows.sort("x")
        errors = [(rows["value"] - rows["low"]).to_list(), (rows["high"] - rows["value"]).to_list()]
        x = [position + (i - 1) * width for position in rows["x"]]
        ax.bar(
            x,
            rows["value"],
            width,
            yerr=errors,
            capsize=2,
            label={"clean": "clean", "speed": "speed change", "pitch": "pitch shift"}[kind],
            error_kw={"linewidth": 0.8},
        )
        for position, value in zip(x, rows["value"], strict=True):
            if value == 0:
                ax.text(position, 0.01, "0", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(DETECTORS)), labels=list(DETECTORS.values()), fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric)
    ax.set_title(SOURCES[ai_source], loc="left")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)


def main(metric: str = "AUC") -> None:
    results = read_results(ROOT / "results" / "evaluate_audio.txt")
    fig, axes = plt.subplots(len(SOURCES), 1, figsize=(11, 10), sharex=True)
    for ax, ai_source in zip(axes, SOURCES, strict=True):
        draw_source(ax, results, ai_source, metric)
    if metric == "AUC":
        for ax in axes:
            ax.axhline(0.5, color="0.4", linestyle=":", linewidth=1)
    fig.suptitle(f"{metric} on my own test audio (error bars: 95 % bootstrap intervals)", fontsize=11)
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=3, loc="upper right", fontsize=8, frameon=False)
    fig.savefig(FIGURES_DIR / f"audio_results_{metric.rstrip('.').lower()}.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:])
