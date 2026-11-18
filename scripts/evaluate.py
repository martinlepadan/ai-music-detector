import itertools

import torch
from torch.utils.data import DataLoader
from train_linear import load_dataset as linear_dataset
from train_robust import load_dataset as robust_dataset

from ai_music_detector.data.authors import AUTHORS_REPO, BANDS
from ai_music_detector.metrics import bootstrap_ci, precision_recall_f1, roc_auc
from ai_music_detector.models.linear import LinearDetector
from ai_music_detector.models.robust import RobustDetector
from ai_music_detector.paths import CHECKPOINTS_DIR
from ai_music_detector.train import predict, predict_robust


def f1(scores: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(scores, labels)[2]


def precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(scores, labels)[0]


METRICS = {"AUC": roc_auc, "F1": f1, "Prec.": precision}


def load_authors_model(ai_source: str, n_bins: int, kind: str = "noattack") -> RobustDetector:
    """The authors' robust detector of `ai_source` trained on `kind`, in our RobustDetector."""
    checkpoint = AUTHORS_REPO / "checkpoints" / ai_source / kind
    checkpoint /= "robustdetector-log_stft-use_conv-lamb=0.1.ckpt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model = RobustDetector(n_bins)
    with torch.no_grad():
        model.weight.copy_(state["linear_proj.weights"][0])
        model.bias.copy_(state["linear_proj.bias"])
    return model


def main(filter_factor: tuple[float, float] = (0.7, 1.4)) -> None:
    """AUC, F1 and precision at 0.5 with 95 % bootstrap intervals, for each source and each (train kind, test kind)
    pair, of our linear and robust detectors and of the authors' robust one."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # the training data has noattack and attack, the test data noattack, resample and pitch_shift
    for ai_source, test_kind in itertools.product(BANDS, ("noattack", "resample", "pitch_shift")):
        linear_test_dataset = linear_dataset(ai_source, "test", test_kind, filter_factor)
        robust_test_dataset = robust_dataset(ai_source, "test", test_kind, filter_factor)

        linear_bins = linear_test_dataset.fakeprints.shape[1]
        robust_bins = robust_test_dataset.tensors[0].shape[1]

        linear_dataloader = DataLoader(linear_test_dataset, batch_size=64, shuffle=False)
        robust_dataloader = DataLoader(robust_test_dataset, batch_size=64, shuffle=False)

        for train_kind in ("noattack", "attack"):
            linear_model = LinearDetector(linear_bins)
            linear_model.load_state_dict(
                torch.load(
                    CHECKPOINTS_DIR / f"linear_{ai_source}_{train_kind}.pt", map_location="cpu", weights_only=True
                )
            )
            robust_model = RobustDetector(robust_bins)
            robust_model.load_state_dict(
                torch.load(
                    CHECKPOINTS_DIR / f"robust_{ai_source}_{train_kind}.pt", map_location="cpu", weights_only=True
                )
            )
            authors_model = load_authors_model(ai_source, robust_bins, train_kind)

            predictions = {
                "linear": predict(linear_model.to(device), linear_dataloader, device),
                "robust": predict_robust(robust_model.to(device), robust_dataloader, device)[:2],
                "robust (authors)": predict_robust(authors_model.to(device), robust_dataloader, device)[:2],
            }

            for detector, (probs, labels) in predictions.items():
                line = f"{ai_source:<10} {detector:<17} {train_kind} vs {test_kind}"
                for name, metric in METRICS.items():
                    low, high = bootstrap_ci(probs, labels, metric, generator=torch.Generator().manual_seed(0))
                    line += f"  {name} {metric(probs, labels):.3f} [{low:.3f}, {high:.3f}]"
                print(line)


if __name__ == "__main__":
    main()
