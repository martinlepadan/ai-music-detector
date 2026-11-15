import pytest
import torch
from torch.utils.data import DataLoader

from ai_music_detector.linear_detector import FakeprintDataset, LinearDetector, preprocess


def test_preprocess_gives_unit_norm_rows():
    fakeprints = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    assert torch.allclose(preprocess(fakeprints), torch.tensor([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]))


def test_preprocess_clamps_before_normalizing():
    # 32 is clamped to 16 first, then (16, 12) has norm 20
    assert torch.allclose(preprocess(torch.tensor([[32.0, 12.0]])), torch.tensor([[0.8, 0.6]]))


def test_preprocess_leaves_an_empty_fakeprint_at_zero():
    out = preprocess(torch.zeros(2, 5))
    assert torch.equal(out, torch.zeros(2, 5))


def test_preprocess_does_not_modify_its_input():
    fakeprints = torch.tensor([[30.0, 4.0]])
    preprocess(fakeprints)
    assert torch.equal(fakeprints, torch.tensor([[30.0, 4.0]]))


def test_dataset_length_and_items():
    fakeprints = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    labels = torch.tensor([0.0, 1.0, 1.0, 0.0])
    dataset = FakeprintDataset(fakeprints, labels)
    assert len(dataset) == 4
    x, y = dataset[2]
    assert torch.equal(x, torch.tensor([6.0, 7.0, 8.0]))
    assert y == 1.0


def test_dataset_works_with_a_dataloader():
    dataset = FakeprintDataset(torch.randn(10, 7), torch.zeros(10))
    x, y = next(iter(DataLoader(dataset, batch_size=4)))
    assert x.shape == (4, 7)
    assert y.shape == (4,)


def test_detector_has_one_weight_per_bin_and_a_bias():
    model = LinearDetector(4087)
    assert sum(p.numel() for p in model.parameters()) == 4087 + 1


def test_detector_outputs_one_logit_per_fakeprint():
    model = LinearDetector(50)
    assert model(torch.randn(8, 50)).shape == (8,)


def test_detector_is_affine():
    torch.manual_seed(0)
    model = LinearDetector(20)
    x1, x2, zero = torch.randn(1, 20), torch.randn(1, 20), torch.zeros(1, 20)
    bias = model(zero)
    # f(a x1 + x2) - b = a (f(x1) - b) + (f(x2) - b)
    lhs = model(3 * x1 + x2) - bias
    rhs = 3 * (model(x1) - bias) + (model(x2) - bias)
    assert lhs.item() == pytest.approx(rhs.item(), abs=1e-5)
