import torch
from torch import nn


class SpectrogramCNN(nn.Module):
    """One block per entry of `channels`: 3x3 convolution, ReLU, 2x2 max pooling, batch norm. Then the average over
    frequencies and frames, dropout, a dense layer of `head` units with swish (SiLU), dropout, and one output.

    `forward` takes spectrograms (N, 1, bins, frames) and returns the logits (N,).
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
        head: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        shapes = [1, *channels]
        layers = []
        for i in range(len(shapes) - 1):
            layers += [
                nn.Conv2d(shapes[i], shapes[i + 1], (3, 3), padding="same"),
                nn.ReLU(),
                nn.MaxPool2d((2, 2)),
                nn.BatchNorm2d(shapes[i + 1]),
            ]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(channels[-1], head), nn.SiLU(), nn.Dropout(dropout), nn.Linear(head, 1)
        )

    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        maps = self.features(spectrograms)
        return self.classifier(maps.mean(dim=(2, 3))).squeeze(-1)
