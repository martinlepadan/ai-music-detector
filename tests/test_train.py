import pytest
import torch
from torch.utils.data import DataLoader

from ai_music_detector.linear_detector import FakeprintDataset, LinearDetector
from ai_music_detector.train import accuracy, predict, train_one_epoch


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
