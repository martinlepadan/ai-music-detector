import math

import pytest
import torch
import torch.nn.functional as F

from ai_music_detector.data.authors import load_authors_fakeprints
from ai_music_detector.models.linear import preprocess
from ai_music_detector.models.robust import (
    RobustDetector,
    estimate_factor,
    factor_to_lag,
    log_band,
    robust_loss,
)
from ai_music_detector.paths import AUTHORS_REPO


def test_log_band_has_bins_per_octave_times_octaves_bins():
    spectrum = torch.rand(8193)
    assert log_band(spectrum, 44_100, 1000, 4000, bins_per_octave=12).shape == (24,)
    # log2(16000 / 5000) = 1.678... octaves, rounded up
    assert log_band(spectrum, 44_100, 5000, 16000).shape == (3222,)


def test_log_band_works_on_a_batch():
    fakeprints = torch.rand(3, 8193)
    out = log_band(fakeprints, 44_100, 5000, 16000)
    assert out.shape == (3, 3222)
    assert torch.allclose(out[1], log_band(fakeprints[1], 44_100, 5000, 16000))


def test_log_band_samples_the_spectrum_at_fmin_times_powers_of_two():
    # a spectrum equal to its own frequency axis: linear interpolation gives back the frequencies exactly
    freqs = torch.fft.rfftfreq(16384, d=1 / 44_100)
    out = log_band(freqs, 44_100, 5000, 16000, bins_per_octave=24)
    expected = 5000 * 2 ** (torch.arange(41) / 24)
    assert torch.allclose(out, expected, rtol=1e-5)


def test_log_band_interpolates_between_bins():
    # 16 bins of 1 Hz: 1.5 Hz falls halfway between bins 1 and 2
    spectrum = torch.zeros(17)
    spectrum[2] = 1.0
    out = log_band(spectrum, 32, 1.5, 6, bins_per_octave=1)
    assert torch.allclose(out, torch.tensor([0.5, 0.0]))


def test_log_band_turns_a_speed_change_into_a_shift():
    freqs = torch.fft.rfftfreq(16384, d=1 / 44_100)

    def bump(center):
        return torch.exp(-((torch.log2(freqs.clamp(min=1)) - math.log2(center)) ** 2) / (2 * 0.1**2))

    factor = 2 ** (5 / 48)
    original = log_band(bump(6000), 44_100, 4000, 12000, bins_per_octave=48)
    sped_up = log_band(bump(6000 * factor), 44_100, 4000, 12000, bins_per_octave=48)
    assert torch.allclose(sped_up[5:], original[:-5], atol=1e-3)


def test_factor_to_lag_puts_no_change_at_the_center():
    assert factor_to_lag(torch.tensor([1.0]), 7).item() == 3
    assert factor_to_lag(torch.tensor([1.0]), 3222).item() == 1610


def test_factor_to_lag_counts_bins_on_the_log_axis():
    factors = 2 ** (torch.tensor([10.0, -10.0, 10.4, 960.0]) / 1920)
    lags = factor_to_lag(factors, 3222)
    assert lags.dtype == torch.long
    assert lags.tolist() == [1620, 1600, 1620, 2570]


def test_detector_has_one_weight_per_log_bin_and_a_bias():
    model = RobustDetector(3222)
    assert sum(p.numel() for p in model.parameters()) == 3222 + 1


def test_detector_outputs_logits_and_cross_correlation():
    logits, cross_corr = RobustDetector(40)(torch.randn(8, 40))
    assert logits.shape == (8,)
    assert cross_corr.shape == (8, 40)


@pytest.mark.parametrize("n_bins", [5, 6])
def test_cross_correlation_compares_the_fakeprint_and_the_filter_at_every_lag(n_bins):
    torch.manual_seed(0)
    model = RobustDetector(n_bins)
    x = torch.randn(1, n_bins)
    _, cross_corr = model(x)
    center = (n_bins - 1) // 2
    w = model.weight.detach()
    for k in range(n_bins):
        expected = sum(x[0, k + f - center] * w[f] for f in range(n_bins) if 0 <= k + f - center < n_bins)
        assert cross_corr[0, k].item() == pytest.approx(expected.item(), abs=1e-5)


def test_logit_is_the_max_of_the_cross_correlation_plus_the_bias():
    torch.manual_seed(0)
    model = RobustDetector(30)
    with torch.no_grad():
        model.bias.fill_(0.5)
    logits, cross_corr = model(torch.randn(4, 30))
    assert torch.allclose(logits, cross_corr.max(dim=1).values + 0.5)


@pytest.mark.parametrize("n_bins", [101, 100])
def test_a_fakeprint_matches_itself_at_lag_zero(n_bins):
    torch.manual_seed(0)
    x = torch.rand(1, n_bins)
    model = RobustDetector(n_bins)
    with torch.no_grad():
        model.weight.copy_(x[0])
    _, cross_corr = model(x)
    assert cross_corr.argmax().item() == factor_to_lag(torch.tensor([1.0]), n_bins).item()


def test_score_does_not_change_when_the_fakeprint_is_shifted():
    torch.manual_seed(0)
    x = torch.zeros(1, 200)
    x[0, 60:140] = torch.rand(80)
    model = RobustDetector(200)
    with torch.no_grad():
        model.weight.copy_(x[0])
    shifted = torch.roll(x, 7, dims=1)
    logit, cross_corr = model(x)
    logit_shifted, cross_corr_shifted = model(shifted)
    assert logit_shifted.item() == pytest.approx(logit.item(), abs=1e-5)
    assert cross_corr_shifted.argmax().item() == cross_corr.argmax().item() + 7


def test_estimate_factor_reads_the_lag_of_the_peak():
    cross_corr = torch.zeros(3, 3222)
    cross_corr[0, 1610] = 1.0
    cross_corr[1, 1620] = 1.0
    cross_corr[2, 1600] = 1.0
    factors = estimate_factor(cross_corr)
    assert torch.allclose(factors, 2 ** (torch.tensor([0.0, 10.0, -10.0]) / 1920))


def test_estimate_factor_inverts_factor_to_lag():
    factors = 2 ** (torch.tensor([-500.0, 0.0, 37.0, 900.0]) / 1920)
    cross_corr = F.one_hot(factor_to_lag(factors, 3222), 3222).float()
    assert torch.allclose(estimate_factor(cross_corr), factors)


def test_loss_without_ai_tracks_is_the_bce():
    logits = torch.tensor([0.3, -1.2])
    labels = torch.zeros(2)
    loss = robust_loss(logits, torch.randn(2, 9), labels, torch.tensor([4, 4]), lamb=0.1)
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(F.binary_cross_entropy_with_logits(logits, labels).item())


def test_loss_adds_the_lag_cross_entropy_of_ai_tracks_only():
    torch.manual_seed(0)
    logits = torch.randn(4)
    cross_corr = torch.randn(4, 9)
    cross_corr[1] = 1000 * torch.arange(9.0)  # a human row: must not count
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    lags = torch.tensor([6, 4, 3, 4])
    loss = robust_loss(logits, cross_corr, labels, lags, lamb=0.1)
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    ce = F.cross_entropy(cross_corr[[0, 2]], torch.tensor([6, 3]))
    assert loss.item() == pytest.approx((bce + 0.1 * ce).item(), rel=1e-5)


def test_forward_and_backward_on_a_batch():
    torch.manual_seed(0)
    model = RobustDetector(64)
    fakeprints = torch.rand(8, 64)
    labels = torch.tensor([1.0, 0.0] * 4)
    lags = factor_to_lag(2 ** (torch.randint(-5, 6, (8,)) / 1920), 64)
    logits, cross_corr = model(fakeprints)
    robust_loss(logits, cross_corr, labels, lags).backward()
    assert model.weight.grad.shape == (64,)
    assert model.weight.grad.abs().sum() > 0
    assert model.bias.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_detector_on_gpu():
    model = RobustDetector(64).to("cuda")
    logits, cross_corr = model(torch.rand(4, 64, device="cuda"))
    assert logits.device.type == "cuda"
    assert cross_corr.shape == (4, 64)


CHECKPOINT = AUTHORS_REPO / "checkpoints" / "suno_v5" / "attack" / "robustdetector-log_stft-use_conv-lamb=0.1.ckpt"


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="authors' data not downloaded")
def test_authors_weights_detect_sped_up_suno_v5():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    model = RobustDetector(3222)
    with torch.no_grad():
        model.weight.copy_(state["linear_proj.weights"][0])
        model.bias.copy_(state["linear_proj.bias"])

    ai, ai_factors, sample_rate = load_authors_fakeprints("suno_v5", "test", "resample")
    human, human_factors, _ = load_authors_fakeprints("human_44100", "test", "resample")
    # the range of speed factors the model was trained on
    keep = (ai_factors > 0.7) & (ai_factors < 1.4)
    keep_human = (human_factors > 0.7) & (human_factors < 1.4)
    with torch.no_grad():
        ai_logits, ai_cross_corr = model(preprocess(log_band(ai[keep], sample_rate, 5000, 16000)))
        human_logits, _ = model(preprocess(log_band(human[keep_human], sample_rate, 5000, 16000)))
    assert (ai_logits > 0).float().mean() > 0.95
    assert (human_logits < 0).float().mean() > 0.95
    # the peak of the cross-correlation finds the speed factor
    error = (estimate_factor(ai_cross_corr) - ai_factors[keep]).abs()
    assert error.median() < 0.01
