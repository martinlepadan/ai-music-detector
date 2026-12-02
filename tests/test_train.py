import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_music_detector.data.clips import SAMPLE_RATE, track_inputs
from ai_music_detector.models.linear import FakeprintDataset, LinearDetector
from ai_music_detector.models.robust import RobustDetector, estimate_factor, factor_to_lag, robust_loss
from ai_music_detector.train import (
    accuracy,
    predict,
    predict_robust,
    predict_tracks,
    train_one_epoch,
    train_robust_one_epoch,
)


def two_blobs(n: int = 200, n_features: int = 10, seed: int = 0) -> FakeprintDataset:
    generator = torch.Generator().manual_seed(seed)
    labels = (torch.arange(n) % 2).float()
    # class 1 is shifted along the first feature: linearly separable
    fakeprints = torch.randn(n, n_features, generator=generator)
    fakeprints[:, 0] += 4 * (2 * labels - 1)
    return FakeprintDataset(fakeprints, labels)


def test_accuracy():
    probs = torch.tensor([0.9, 0.2, 0.6, 0.4])
    labels = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert accuracy(probs, labels) == pytest.approx(0.75)
    assert accuracy(probs, labels, threshold=0.7) == pytest.approx(1.0)


def test_train_one_epoch_returns_the_mean_loss_and_updates_the_weights():
    torch.manual_seed(0)
    model = LinearDetector(10)
    before = [p.detach().clone() for p in model.parameters()]
    loader = DataLoader(two_blobs(), batch_size=32, shuffle=True)
    loss = train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.1), "cpu")
    assert isinstance(loss, float)
    assert 0 < loss < 2
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))


def test_training_reduces_the_loss_and_separates_the_blobs():
    torch.manual_seed(0)
    model = LinearDetector(10)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    train_loader = DataLoader(two_blobs(), batch_size=32, shuffle=True)
    losses = [train_one_epoch(model, train_loader, optimizer, "cpu") for _ in range(20)]
    assert losses[-1] < losses[0] / 3

    probs, labels = predict(model, DataLoader(two_blobs(seed=1), batch_size=50), "cpu")
    assert accuracy(probs, labels) > 0.95


def test_predict_keeps_the_order_and_returns_probabilities():
    torch.manual_seed(0)
    model = LinearDetector(10)
    dataset = two_blobs(n=30)
    probs, labels = predict(model, DataLoader(dataset, batch_size=7), "cpu")
    assert probs.shape == (30,)
    assert torch.equal(labels, dataset.labels)
    assert ((probs >= 0) & (probs <= 1)).all()
    assert not probs.requires_grad


def test_predict_matches_the_sigmoid_of_the_logits():
    torch.manual_seed(0)
    model = LinearDetector(10)
    dataset = two_blobs(n=12)
    probs, _ = predict(model, DataLoader(dataset, batch_size=5), "cpu")
    assert torch.allclose(probs, torch.sigmoid(model(dataset.fakeprints)).detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_train_and_predict_on_gpu():
    model = LinearDetector(10).to("cuda")
    loader = DataLoader(two_blobs(), batch_size=32)
    train_one_epoch(model, loader, torch.optim.Adam(model.parameters(), lr=0.05), "cuda")
    probs, _ = predict(model, loader, "cuda")
    assert probs.device.type == "cpu"


def shifted_patterns(n: int = 120, n_bins: int = 64, seed: int = 0) -> TensorDataset:
    """(fakeprints, labels, lags): AI rows are one pattern shifted by a random lag, human rows are noise."""
    generator = torch.Generator().manual_seed(seed)
    pattern = torch.zeros(n_bins)
    pattern[[20, 26, 35, 44]] = 1.0
    labels = (torch.arange(n) % 2).float()
    shifts = torch.randint(-8, 9, (n,), generator=generator)
    fakeprints = 0.3 * torch.rand(n, n_bins, generator=generator)
    for i in range(n):
        if labels[i] == 1:
            fakeprints[i] += torch.roll(pattern, int(shifts[i]))
    factors = 2 ** (shifts / 1920)
    return TensorDataset(fakeprints, labels, factor_to_lag(factors, n_bins))


def test_train_robust_one_epoch_returns_the_loss_before_the_step():
    torch.manual_seed(0)
    model = RobustDetector(64)
    dataset = shifted_patterns(n=40)
    x, y, lags = dataset.tensors
    expected = robust_loss(*model(x), y, lags, lamb=0.05).item()
    loss = train_robust_one_epoch(
        model, DataLoader(dataset, batch_size=40), torch.optim.SGD(model.parameters(), lr=0.1), "cpu"
    )
    assert isinstance(loss, float)
    assert loss == pytest.approx(expected, rel=1e-5)


def test_train_robust_one_epoch_weights_each_batch_by_its_size():
    torch.manual_seed(0)
    model = RobustDetector(64)
    dataset = shifted_patterns(n=50)
    x, y, lags = dataset.tensors
    # batches of 32 and 18; a learning rate of 0 keeps the weights fixed
    batches = (slice(0, 32), slice(32, 50))
    per_example = sum(robust_loss(*model(x[s]), y[s], lags[s]).item() * len(y[s]) for s in batches)
    loss = train_robust_one_epoch(
        model, DataLoader(dataset, batch_size=32), torch.optim.SGD(model.parameters(), lr=0.0), "cpu"
    )
    assert loss == pytest.approx(per_example / 50, rel=1e-5)


def test_train_robust_one_epoch_uses_lamb():
    torch.manual_seed(0)
    model = RobustDetector(64)
    loader = DataLoader(shifted_patterns(n=40), batch_size=40)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    without = train_robust_one_epoch(model, loader, optimizer, "cpu", lamb=0.0)
    with_ce = train_robust_one_epoch(model, loader, optimizer, "cpu", lamb=1.0)
    assert with_ce > without


def test_train_robust_one_epoch_updates_the_filter_and_the_bias():
    torch.manual_seed(0)
    model = RobustDetector(64)
    before = copy.deepcopy(model.state_dict())
    loader = DataLoader(shifted_patterns(), batch_size=32, shuffle=True)
    train_robust_one_epoch(model, loader, torch.optim.Adam(model.parameters(), lr=0.05), "cpu")
    assert not torch.equal(before["weight"], model.weight)
    assert not torch.equal(before["bias"], model.bias)


def test_robust_training_detects_and_locates_shifted_patterns():
    torch.manual_seed(0)
    model = RobustDetector(64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loader = DataLoader(shifted_patterns(), batch_size=32, shuffle=True)
    losses = [train_robust_one_epoch(model, loader, optimizer, "cpu", lamb=0.5) for _ in range(60)]
    assert losses[-1] < losses[0] / 3

    test_set = shifted_patterns(seed=1)
    probs, labels, factors = predict_robust(model, DataLoader(test_set, batch_size=50), "cpu")
    assert accuracy(probs, labels) > 0.95
    ai = labels == 1
    expected = 2 ** ((test_set.tensors[2][ai] - (64 - 1) // 2) / 1920)
    assert (factors[ai] == expected).float().mean() > 0.9


def test_predict_robust_keeps_the_order_and_matches_the_model():
    torch.manual_seed(0)
    model = RobustDetector(64)
    dataset = shifted_patterns(n=30)
    x, y, _ = dataset.tensors
    probs, labels, factors = predict_robust(model, DataLoader(dataset, batch_size=7), "cpu", bins_per_octave=24)
    logits, cross_corr = model(x)
    assert probs.shape == labels.shape == factors.shape == (30,)
    assert torch.equal(labels, y)
    assert torch.allclose(probs, torch.sigmoid(logits).detach())
    assert torch.allclose(factors, estimate_factor(cross_corr.detach(), bins_per_octave=24))
    assert not probs.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_robust_train_and_predict_on_gpu():
    model = RobustDetector(64).to("cuda")
    loader = DataLoader(shifted_patterns(), batch_size=32)
    train_robust_one_epoch(model, loader, torch.optim.Adam(model.parameters(), lr=0.05), "cuda")
    probs, _, factors = predict_robust(model, loader, "cuda")
    assert probs.device.type == factors.device.type == "cpu"


class MeanLevel(nn.Module):
    """A stand-in for the CNN: the logit is the mean of the spectrogram, so a loud excerpt scores higher."""

    def __init__(self) -> None:
        super().__init__()
        self.dropout = nn.Dropout(0.5)
        self.batch_sizes = []

    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        self.batch_sizes.append(len(spectrograms))
        return self.dropout(spectrograms).mean(dim=(1, 2, 3))


def noise_clips(levels: list[float], seconds: float = 2.0) -> torch.Tensor:
    # the noise fades in, so that the excerpts of a track get different scores
    generator = torch.Generator().manual_seed(0)
    n_samples = round(seconds * SAMPLE_RATE)
    noise = torch.randn(len(levels), 2, n_samples, generator=generator) * torch.linspace(0, 1, n_samples) ** 2
    return (torch.tensor(levels)[:, None, None] * noise * 3000).round().to(torch.int16)


def test_predict_tracks_averages_the_excerpt_probabilities():
    model = MeanLevel()
    clips = noise_clips([0.0, 1.0, 0.1])
    probs = predict_tracks(model, clips, cutoff_hz=16_000, device="cpu", n_excerpts=4)
    assert probs.shape == (3,)
    assert probs[0] < probs[2] < probs[1]
    expected = torch.sigmoid(track_inputs(clips[1], 16_000, 4).mean(dim=(1, 2, 3))).mean()
    assert probs[1].item() == pytest.approx(expected.item(), rel=1e-5)


def test_predict_tracks_runs_the_model_in_eval_mode_once_per_track():
    model = MeanLevel()
    predict_tracks(model, noise_clips([1.0, 1.0]), cutoff_hz=8000, device="cpu", n_excerpts=6)
    assert not model.training
    assert model.batch_sizes == [6, 6]
