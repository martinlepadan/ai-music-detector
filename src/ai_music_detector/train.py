import torch
from torch import nn
from torch.utils.data import DataLoader

from ai_music_detector.data.clips import track_inputs
from ai_music_detector.models.robust import RobustDetector, estimate_factor, robust_loss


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


def train_robust_one_epoch(
    model: RobustDetector, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str, lamb: float = 0.05
) -> float:
    """One pass over `loader`, which yields (fakeprints, labels, lags), with `robust_loss`.

    Returns the mean loss per example.
    """
    model.train()
    epoch_loss = 0
    for x, y, lags in loader:
        inputs, targets, device_lags = x.to(device), y.to(device), lags.to(device)
        logits, cross_corr = model(inputs)
        loss = robust_loss(logits, cross_corr, targets, device_lags, lamb)
        epoch_loss += loss.item() * len(y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return epoch_loss / len(loader.dataset)


def predict_robust(
    model: RobustDetector, loader: DataLoader, device: str, bins_per_octave: int = 1920
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """P(AI), labels and estimated speed factors for every example of `loader`, in order, as CPU tensors (N,).

    `loader` yields (fakeprints, labels, lags) as for training; the lags are not used. No gradient.
    """
    model.eval()
    probs, labels, estimate_speed_factor = [], [], []

    with torch.no_grad():
        for x, y, _ in loader:
            inputs = x.to(device)
            logits, cross_corr = model(inputs)
            sf = estimate_factor(cross_corr, bins_per_octave)

            prob = torch.sigmoid(logits)
            probs.append(prob.cpu())
            labels.append(y)
            estimate_speed_factor.append(sf.cpu())

    return torch.cat(probs), torch.cat(labels), torch.cat(estimate_speed_factor)


def predict_tracks(
    model: nn.Module, clips: torch.Tensor, cutoff_hz: float, device: str, n_excerpts: int = 8
) -> torch.Tensor:
    """P(AI) of each int16 clip (N, 2, samples): the mean of the probabilities of its `n_excerpts` excerpts
    (`track_inputs`), the model being run once per clip. CPU tensor (N,), no gradient.
    """
    model.eval()
    clips = clips.to(device)
    probs = []
    with torch.no_grad():
        for clip in clips:
            logits = model(track_inputs(clip, cutoff_hz, n_excerpts))
            probs.append(torch.sigmoid(logits).mean())

    return torch.tensor(probs)
