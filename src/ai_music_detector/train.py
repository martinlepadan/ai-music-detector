import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str) -> float:
    """One pass over `loader` with the binary cross-entropy on the logits. Returns the mean loss per example."""
    model.train()
    bce_loss = nn.BCEWithLogitsLoss()
    epoch_loss = 0
    for x, y in loader:
        inputs, targets = x.to(device), y.to(device)

        loss = bce_loss(model(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * len(y)

    return epoch_loss / len(loader.dataset)


def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """P(AI) and labels for every example of `loader`, in order, as CPU tensors of shape (N,). No gradient."""
    model.eval()
    probs, labels = [], []

    with torch.no_grad():
        for x, y in loader:
            inputs = x.to(device)
            prob = torch.sigmoid(model(inputs))

            probs.append(prob.cpu())
            labels.append(y)

    return torch.cat(probs), torch.cat(labels)


def accuracy(probs: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> float:
    """Share of examples where (probs >= threshold) matches the 0/1 label."""
    return ((probs >= threshold).float() == labels).float().mean().item()
