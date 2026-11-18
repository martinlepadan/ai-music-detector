import sys

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from ai_music_detector.data.authors import BANDS, load_ai_vs_human
from ai_music_detector.metrics import roc_auc
from ai_music_detector.models.linear import preprocess
from ai_music_detector.models.robust import RobustDetector, factor_to_lag, log_band
from ai_music_detector.paths import CHECKPOINTS_DIR
from ai_music_detector.train import accuracy, predict_robust, train_robust_one_epoch


def load_dataset(
    ai_source: str, split: str, kind: str = "noattack", filter_factor: tuple[float, float] | None = None
) -> TensorDataset:
    """(fakeprints, labels, lags) of the `kind` fakeprints of `ai_source` and its human counterpart,
    on the log-frequency axis of the band of `BANDS`, preprocessed."""
    _, fmin, fmax = BANDS[ai_source]
    fakeprints, labels, factors, sample_rate = load_ai_vs_human(ai_source, split, kind)
    processed_fakeprints = preprocess(log_band(fakeprints, sample_rate, fmin, fmax))
    lags = factor_to_lag(factors, processed_fakeprints.shape[1])
    if filter_factor:
        mask = (factors > filter_factor[0]) & (factors < filter_factor[1])
        processed_fakeprints = processed_fakeprints[mask]
        labels = labels[mask]
        lags = lags[mask]
    return TensorDataset(processed_fakeprints, labels, lags)


def main(ai_source: str, kind: str = "noattack", epochs: int = 50) -> None:
    """Train the robust detector on the `kind` train split of `ai_source`, print the train loss and validation AUC
    at each epoch, then the `noattack` test AUC and accuracy, and save the weights in
    checkpoints/robust_{ai_source}_{kind}.pt."""
    dataset = load_dataset(ai_source, "train", kind)
    n_bins = dataset.tensors[0].shape[1]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [0.9, 0.1], generator=torch.Generator().manual_seed(0)
    )
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = RobustDetector(n_bins).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    print(f"{ai_source}: {len(train_dataset)} train, {len(val_dataset)} val, {n_bins} bins, {device}")
    for epoch in range(1, epochs + 1):
        epoch_loss = train_robust_one_epoch(model, train_dataloader, optimizer, device)
        probs, labels, _ = predict_robust(model, val_dataloader, device)
        print(f"epoch {epoch:>2}/{epochs}  loss {epoch_loss:.4f}  val AUC {roc_auc(probs, labels):.4f}")

    test_dataset = load_dataset(ai_source, "test")
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    probs, labels, _ = predict_robust(model, test_dataloader, device)
    print(f"test AUC {roc_auc(probs, labels):.4f}  acc {accuracy(probs, labels):.2%} on {len(test_dataset)} tracks")

    checkpoint = CHECKPOINTS_DIR / f"robust_{ai_source}_{kind}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    print(f"weights saved to {checkpoint}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "noattack")
