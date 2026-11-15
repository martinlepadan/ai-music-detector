import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset


def preprocess(fakeprints: torch.Tensor, max_value: float = 16.0) -> torch.Tensor:
    """(N, bins) fakeprints clamped at `max_value`, then scaled so that each row has a Euclidean norm of 1.

    A row of zeros stays at zero.
    """
    return F.normalize(fakeprints.clamp(max=max_value), dim=1)


class FakeprintDataset(Dataset):
    """(fakeprint, label) pairs from a (N, bins) tensor and a (N,) tensor of 0. (human) / 1. (AI) labels."""

    def __init__(self, fakeprints: torch.Tensor, labels: torch.Tensor) -> None:
        self.fakeprints = fakeprints
        self.labels = labels

    def __len__(self) -> int:
        return self.fakeprints.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fakeprints[index], self.labels[index]


class LinearDetector(nn.Module):
    """Logistic regression on a preprocessed fakeprint: one weight per bin plus a bias.

    `forward` returns the logits, shape (N,): apply a sigmoid to get P(AI).
    """

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, fakeprints: torch.Tensor) -> torch.Tensor:
        return self.linear(fakeprints).squeeze(-1)
