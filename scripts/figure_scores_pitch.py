"""Figure 2 of the README: why the AUC holds under pitch shift while the F1 collapses."""

import matplotlib.pyplot as plt
import torch

from ai_music_detector.data.authors import BANDS
from ai_music_detector.models.linear import preprocess
from ai_music_detector.models.robust import RobustDetector, log_band
from ai_music_detector.paths import CHECKPOINTS_DIR, FAKEPRINTS_DIR, FIGURES_DIR


def load_robust(ai_source: str, n_bins: int, train_kind: str) -> RobustDetector:
    """Our robust detector of `ai_source` trained on `train_kind`, in eval mode."""
    robust = RobustDetector(n_bins)
    checkpoint = CHECKPOINTS_DIR / f"robust_{ai_source}_{train_kind}.pt"
    robust.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return robust.eval()


def robust_scores(ai_source: str, kind: str, train_kind: str = "attack") -> torch.Tensor:
    """P(AI) of our robust detector trained on `train_kind`, on the cached fingerprints of the test tracks of
    `ai_source` under `kind` (clean, speed, pitch): AI tracks first, then as many humans. Shape (N,).
    """
    prints = torch.load(FAKEPRINTS_DIR / f"{ai_source}_{kind}.pt")
    human_source, fmin, fmax = BANDS[ai_source]
    sample_rate = 16_000 if "16000" in human_source else 44_100
    robust_fakeprints = preprocess(log_band(prints, sample_rate, fmin, fmax))
    model = load_robust(ai_source, robust_fakeprints.shape[1], train_kind)

    with torch.no_grad():
        logits, _ = model(robust_fakeprints)
    return torch.sigmoid(logits)


def draw_histograms(ax: plt.Axes, groups: dict[str, torch.Tensor]) -> None:
    """One histogram of P(AI) per (label, scores) of `groups` on shared log-spaced bins, and the 0.5 threshold."""
    # Log bins: on a linear axis, humans (P ~ 0.02) and pitch-shifted AI (P ~ 0.1 to 0.3) share the first bin.
    bins = torch.logspace(-2.5, 0, 26)
    for label, scores in groups.items():
        ax.hist(scores.clamp(min=10**-2.5), bins=bins, alpha=0.55, label=f"{label} ({len(scores)})")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("P(AI), log scale")


def main(train_kind: str = "attack") -> None:
    sources = {"suno_v3_5": "Suno v3.5", "udio_v120": "Udio", "suno_v5": "Suno v5"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (ai_source, name) in zip(axes, sources.items(), strict=True):
        clean = robust_scores(ai_source, "clean", train_kind)
        pitch = robust_scores(ai_source, "pitch", train_kind)
        n_ai = len(clean) // 2
        draw_histograms(
            ax,
            {"human, pitch shifted": pitch[n_ai:], "AI, clean": clean[:n_ai], "AI, pitch shifted": pitch[:n_ai]},
        )
        ax.set_title(name)
    axes[0].set_ylabel("test tracks")
    axes[0].text(0.47, 0.55, "threshold 0.5", transform=axes[0].get_xaxis_transform(), ha="right", fontsize=8)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Robust 2026 detector (ours, trained on attack): pitch shift pulls AI scores under 0.5 but mostly not down "
        "to the humans' level,\nso the ranking (AUC) holds and the decision at 0.5 (F1) fails",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scores_pitch.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
