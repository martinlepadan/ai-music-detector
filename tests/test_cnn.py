import pytest
import torch
from torch import nn

from ai_music_detector.models.cnn import SpectrogramCNN


def test_returns_one_logit_per_spectrogram():
    torch.manual_seed(0)
    model = SpectrogramCNN().eval()
    assert model(torch.randn(3, 1, 744, 68)).shape == (3,)
    assert model(torch.randn(2, 1, 372, 68)).shape == (2,)


def test_has_the_size_of_the_paper():
    # 1.6 M parameters in the paper
    assert sum(p.numel() for p in SpectrogramCNN().parameters()) == 1_640_289


def test_follows_the_arguments():
    model = SpectrogramCNN(channels=(4, 8), head=16)
    # convolutions 1*4*9+4 and 4*8*9+8, batch norms 2*4 and 2*8, dense 8*16+16 and 16+1
    assert sum(p.numel() for p in model.parameters()) == 40 + 296 + 8 + 16 + 144 + 17
    assert model.eval()(torch.randn(2, 1, 16, 16)).shape == (2,)


def test_six_blocks_with_batch_norm_and_max_pooling():
    model = SpectrogramCNN()
    assert sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()) == 6
    assert sum(isinstance(m, nn.MaxPool2d) for m in model.modules()) == 6
    assert sum(isinstance(m, nn.Dropout) for m in model.modules()) == 2


def test_global_pooling_accepts_any_duration():
    torch.manual_seed(0)
    model = SpectrogramCNN().eval()
    assert model(torch.randn(1, 1, 744, 68)).shape == model(torch.randn(1, 1, 744, 200)).shape == (1,)


def test_returns_logits_not_probabilities():
    model = SpectrogramCNN().eval()
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(-3.0)
    assert model(torch.randn(2, 1, 744, 68)).tolist() == pytest.approx([-3.0, -3.0])


def test_dropout_only_in_training():
    torch.manual_seed(0)
    model = SpectrogramCNN()
    x = torch.randn(4, 1, 744, 68)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    assert not torch.equal(model(x), model(x))


def test_gradients_reach_the_first_convolution():
    torch.manual_seed(0)
    model = SpectrogramCNN()
    loss = nn.functional.binary_cross_entropy_with_logits(model(torch.randn(4, 1, 744, 68)), torch.ones(4))
    loss.backward()
    first = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    assert first.weight.grad is not None
    assert first.weight.grad.abs().sum() > 0
