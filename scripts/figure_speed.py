"""Figure 3 of the paper: F1 of the detectors trained on `attack`, by slice of speed factor, on the whole
`resample` test of Suno v5 (x0.5 to x2).

uv run scripts/figure_speed.py
"""

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from ai_music_detector.data.authors import linear_dataset, load_ai_vs_human, robust_dataset
from ai_music_detector.metrics import precision_recall_f1
from ai_music_detector.models.linear import LinearDetector
from ai_music_detector.models.robust import RobustDetector
from ai_music_detector.paths import CHECKPOINTS_DIR, ROOT
from ai_music_detector.train import predict, predict_robust


def f1_by_slice(scores: torch.Tensor, labels: torch.Tensor, factors: torch.Tensor, edges: torch.Tensor) -> list[float]:
    slices = torch.bucketize(factors, edges[1:-1])
    return [precision_recall_f1(scores[slices == k], labels[slices == k])[2] for k in range(len(edges) - 1)]


def main(ai_source: str = "suno_v5") -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    factors = load_ai_vs_human(ai_source, "test", "resample")[2]

    linear_test = linear_dataset(ai_source, "test", "resample")
    linear_model = LinearDetector(linear_test.fakeprints.shape[1])
    linear_model.load_state_dict(
        torch.load(CHECKPOINTS_DIR / f"linear_{ai_source}_attack.pt", map_location="cpu", weights_only=True)
    )
    linear_scores, labels = predict(linear_model.to(device), DataLoader(linear_test, batch_size=64), device)

    robust_test = robust_dataset(ai_source, "test", "resample")
    robust_model = RobustDetector(robust_test.tensors[0].shape[1])
    robust_model.load_state_dict(
        torch.load(CHECKPOINTS_DIR / f"robust_{ai_source}_attack.pt", map_location="cpu", weights_only=True)
    )
    robust_scores, robust_labels, _ = predict_robust(
        robust_model.to(device), DataLoader(robust_test, batch_size=64), device
    )
    assert torch.equal(labels, robust_labels)

    edges = torch.arange(0.5, 2.05, 0.1)
    centers = ((edges[:-1] + edges[1:]) / 2).tolist()

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axvspan(0.7, 1.4, color="0.9", label="speeds seen in training")
    ax.plot(centers, f1_by_slice(robust_scores, labels, factors, edges), marker="o", label="robust (2026)")
    ax.plot(centers, f1_by_slice(linear_scores, labels, factors, edges), marker="s", label="linear (2025)")
    ax.axhline(0.8, color="0.6", linestyle=":", linewidth=1)
    ax.set_xlabel("speed factor")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title(f"{ai_source}, F1 at each speed (both trained with speed changes)", fontsize=10)
    ax.legend(loc="lower left")
    figure = ROOT / "figures" / f"f1_by_factor_{ai_source}.png"
    figure.parent.mkdir(exist_ok=True)
    fig.savefig(figure, dpi=150, bbox_inches="tight")
    print(f"figure saved to {figure}")


if __name__ == "__main__":
    main()
