import pytest
import torch

pytestmark = pytest.mark.gpu


def test_cuda_available() -> None:
    assert torch.cuda.is_available(), "PyTorch does not see the GPU: check `nvidia-smi` and `prime-select query`"


def test_tensor_on_gpu() -> None:
    x = torch.ones(3, device="cuda")
    assert x.sum().item() == 3
