"""Train the 2024 CNN on our clips of one AI source and its humans, keep the weights of the lowest validation loss
in checkpoints/cnn_{source}.pt.

uv run python scripts/train_cnn.py source [max_epochs] [device]
"""

import sys
from copy import deepcopy

import torch
from torch.nn.functional import binary_cross_entropy
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ai_music_detector.data.authors import BANDS
from ai_music_detector.data.clips import ClipDataset
from ai_music_detector.metrics import roc_auc
from ai_music_detector.models.cnn import SpectrogramCNN
from ai_music_detector.paths import CHECKPOINTS_DIR, CLIPS_DIR
from ai_music_detector.train import predict, predict_tracks, train_one_epoch


def main(ai_source: str, max_epochs: int = 1000, device: str = "cuda"):
    human_source = BANDS[ai_source][0]

    ai_train_dataset = torch.load(CLIPS_DIR / f"{ai_source}_train.pt")
    human_train_dataset = torch.load(CLIPS_DIR / f"{human_source}_train.pt")
    train_labels = torch.cat([torch.ones(len(ai_train_dataset)), torch.zeros(len(ai_train_dataset))])

    ai_val_dataset = torch.load(CLIPS_DIR / f"{ai_source}_val.pt")
    human_val_dataset = torch.load(CLIPS_DIR / f"{human_source}_val.pt")
    val_labels = torch.cat([torch.ones(len(ai_val_dataset)), torch.zeros(len(ai_val_dataset))])

    raw_train_dataset = torch.cat([ai_train_dataset, human_train_dataset[: len(ai_train_dataset)]])
    raw_val_dataset = torch.cat([ai_val_dataset, human_val_dataset[: len(ai_val_dataset)]])

    train_dataset = ClipDataset(raw_train_dataset, train_labels, BANDS[ai_source][2])
    val_dataset = ClipDataset(raw_val_dataset, val_labels, BANDS[ai_source][2])

    train_dataloader = DataLoader(train_dataset, batch_size=50, shuffle=True, num_workers=4)
    val_dataloader = DataLoader(val_dataset, batch_size=50, shuffle=False, num_workers=4)

    cnn_model = SpectrogramCNN().to(device)
    optimizer = Adam(cnn_model.parameters(), lr=1e-3)
    reduce_lr = ReduceLROnPlateau(optimizer, factor=0.1, patience=10)

    print(
        f"{ai_source}: {len(train_dataset)} train clips, {len(val_dataset)} val clips, "
        f"cutoff {val_dataset.cutoff_hz} Hz, {device}"
    )
    best_weights = deepcopy(cnn_model.state_dict())
    best_val_loss = float("inf")
    count = 0
    for epoch in range(max_epochs):
        count += 1
        epoch_loss = train_one_epoch(cnn_model, train_dataloader, optimizer, device)
        probs, labels = predict(cnn_model, val_dataloader, device)
        val_loss = binary_cross_entropy(probs, labels)
        reduce_lr.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = deepcopy(cnn_model.state_dict())
            count = 0

        print(
            f"epoch {epoch + 1:>3}  loss {epoch_loss:.4f}  val loss {val_loss:.4f}  "
            f"val AUC {roc_auc(probs, labels):.4f}  lr {optimizer.param_groups[0]['lr']:.0e}"
            + ("  *" if count == 0 else "")
        )

        if count >= 20:
            print(f"no better val loss for 20 epochs, best {best_val_loss:.4f}")
            break

    cnn_model.load_state_dict(best_weights)
    n_excerpts = 8
    probs = predict_tracks(cnn_model, val_dataloader.dataset.clips, BANDS[ai_source][2], device, n_excerpts)
    final_auc = roc_auc(probs, val_labels)
    print(f"val AUC by track ({n_excerpts} excerpts each): {final_auc:.4f} on {len(val_labels)} tracks")

    checkpoint = CHECKPOINTS_DIR / f"cnn_{ai_source}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cnn_model.state_dict(), checkpoint)
    print(f"weights saved to {checkpoint}")


if __name__ == "__main__":
    max_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    main(sys.argv[1], max_epochs, sys.argv[3] if len(sys.argv) > 3 else "cuda")
