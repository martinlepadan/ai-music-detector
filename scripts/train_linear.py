import sys
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from ai_music_detector.fakeprint import crop_band
from ai_music_detector.fetch_data import load_authors_fakeprints
from ai_music_detector.linear_detector import FakeprintDataset, LinearDetector, preprocess
from ai_music_detector.train import accuracy, predict, train_one_epoch

# AI source -> (human source at the same sample rate, fmin, fmax in Hz)
BANDS = {
    "suno_v3_5": ("human_16000", 1000, 7000),
    "udio_v120": ("human_16000", 1000, 7000),
    "suno_v5": ("human_44100", 5000, 16000),
}
CHECKPOINTS = Path(__file__).parents[1] / "checkpoints"


def load_dataset(ai_source: str, split: str) -> FakeprintDataset:
    """Preprocessed `noattack` fakeprints of `ai_source` (label 1.) and of its human counterpart (label 0.),
    cropped to the band of `BANDS`."""
    human_source, fmin, fmax = BANDS[ai_source]

    ai_fakeprints, _, ai_sample_rate = load_authors_fakeprints(ai_source, split, "noattack")
    human_fakeprints, _, human_sample_rate = load_authors_fakeprints(human_source, split, "noattack")

    if ai_sample_rate != human_sample_rate:
        raise ValueError(
            f"Fakeprints from both sources should be the same sample rate: {ai_sample_rate} != {human_sample_rate}"
        )

    fakeprints = torch.cat([ai_fakeprints, human_fakeprints])
    labels = torch.cat([torch.ones(ai_fakeprints.shape[0]), torch.zeros(human_fakeprints.shape[0])])

    processed_fakeprints = preprocess(crop_band(fakeprints, ai_sample_rate, fmin, fmax))

    return FakeprintDataset(processed_fakeprints, labels)


def main(ai_source: str, epochs: int = 20) -> None:
    """Train the linear detector on the train split of `ai_source`, print the train loss and validation accuracy
    at each epoch, then the test accuracy, and save the weights in checkpoints/linear_{ai_source}.pt."""
    dataset = load_dataset(ai_source, "train")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [0.9, 0.1], generator=torch.Generator().manual_seed(0)
    )
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = LinearDetector(dataset.fakeprints.shape[1]).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3)

    losses = []
    val_acc = []
    print(
        f"{ai_source}: {len(train_dataset)} train, {len(val_dataset)} val, {dataset.fakeprints.shape[1]} bins, {device}"
    )
    for epoch in range(1, epochs + 1):
        epoch_loss = train_one_epoch(model, train_dataloader, optimizer, device)
        losses.append(epoch_loss)

        probs, labels = predict(model, val_dataloader, device)
        epoch_val_acc = accuracy(probs, labels)
        val_acc.append(epoch_val_acc)
        print(f"epoch {epoch:>2}/{epochs}  loss {epoch_loss:.4f}  val acc {epoch_val_acc:6.2%}")

    test_dataset = load_dataset(ai_source, "test")
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    probs, labels = predict(model, test_dataloader, device)
    test_acc = accuracy(probs, labels)
    print(f"test acc {test_acc:.2%} on {len(test_dataset)} tracks")

    checkpoint = CHECKPOINTS / f"linear_{ai_source}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    print(f"weights saved to {checkpoint}")


if __name__ == "__main__":
    main(sys.argv[1])
