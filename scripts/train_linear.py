import sys

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from ai_music_detector.data.authors import BANDS, load_ai_vs_human
from ai_music_detector.dsp.fakeprint import crop_band
from ai_music_detector.models.linear import FakeprintDataset, LinearDetector, preprocess
from ai_music_detector.paths import CHECKPOINTS_DIR
from ai_music_detector.train import accuracy, predict, train_one_epoch


def load_dataset(
    ai_source: str, split: str, kind: str = "noattack", filter_factor: tuple[float, float] | None = None
) -> FakeprintDataset:
    """Preprocessed `kind` fakeprints of `ai_source` (label 1.) and of its human counterpart (label 0.),
    cropped to the band of `BANDS`."""
    _, fmin, fmax = BANDS[ai_source]
    fakeprints, labels, factors, sample_rate = load_ai_vs_human(ai_source, split, kind)
    if filter_factor:
        mask = (factors > filter_factor[0]) & (factors < filter_factor[1])
        fakeprints = fakeprints[mask]
        labels = labels[mask]

    return FakeprintDataset(preprocess(crop_band(fakeprints, sample_rate, fmin, fmax)), labels)


def main(ai_source: str, kind: str = "noattack", epochs: int = 20) -> None:
    """Train the linear detector on the `kind` train split of `ai_source`, print the train loss and validation
    accuracy at each epoch, then the `noattack` test accuracy, and save the weights in
    checkpoints/linear_{ai_source}_{kind}.pt."""
    dataset = load_dataset(ai_source, "train", kind)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [0.9, 0.1], generator=torch.Generator().manual_seed(0)
    )
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = LinearDetector(dataset.fakeprints.shape[1]).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3)

    print(
        f"{ai_source}: {len(train_dataset)} train, {len(val_dataset)} val, {dataset.fakeprints.shape[1]} bins, {device}"
    )
    for epoch in range(1, epochs + 1):
        epoch_loss = train_one_epoch(model, train_dataloader, optimizer, device)
        probs, labels = predict(model, val_dataloader, device)
        epoch_val_acc = accuracy(probs, labels)
        print(f"epoch {epoch:>2}/{epochs}  loss {epoch_loss:.4f}  val acc {epoch_val_acc:6.2%}")

    test_dataset = load_dataset(ai_source, "test")
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    probs, labels = predict(model, test_dataloader, device)
    test_acc = accuracy(probs, labels)
    print(f"test acc {test_acc:.2%} on {len(test_dataset)} tracks")

    checkpoint = CHECKPOINTS_DIR / f"linear_{ai_source}_{kind}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    print(f"weights saved to {checkpoint}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "noattack")
