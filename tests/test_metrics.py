import pytest
import torch

from ai_music_detector.metrics import (
    bootstrap_ci,
    confusion_counts,
    precision_recall_f1,
    roc_auc,
    roc_curve,
    threshold_at_fpr,
)

# 4 AI tracks then 6 human tracks
PROBS = torch.tensor([0.9, 0.8, 0.6, 0.3, 0.7, 0.4, 0.2, 0.2, 0.1, 0.05])
LABELS = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_confusion_counts():
    assert confusion_counts(PROBS, LABELS) == (3, 1, 5, 1)
    assert confusion_counts(PROBS, LABELS, threshold=0.75) == (2, 0, 6, 2)


def test_a_probability_equal_to_the_threshold_counts_as_ai():
    assert confusion_counts(torch.tensor([0.5]), torch.tensor([1.0])) == (1, 0, 0, 0)


def test_confusion_counts_are_python_ints():
    assert all(type(count) is int for count in confusion_counts(PROBS, LABELS))


def test_precision_recall_f1():
    precision, recall, f1 = precision_recall_f1(PROBS, LABELS)
    assert precision == pytest.approx(3 / 4)
    assert recall == pytest.approx(3 / 4)
    assert f1 == pytest.approx(3 / 4)
    precision, recall, f1 = precision_recall_f1(PROBS, LABELS, threshold=0.75)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(2 / 3)


def test_f1_is_the_harmonic_mean_not_the_arithmetic_one():
    # everything flagged AI: recall 1, precision 4/10
    precision, recall, f1 = precision_recall_f1(PROBS, LABELS, threshold=0.0)
    assert (precision, recall) == (pytest.approx(0.4), pytest.approx(1.0))
    assert f1 == pytest.approx(2 * 0.4 / 1.4)


def test_nothing_flagged_gives_zeros_instead_of_nan():
    assert precision_recall_f1(PROBS, LABELS, threshold=1.5) == (0.0, 0.0, 0.0)


def test_roc_curve_on_the_toy_example():
    fpr, tpr, thresholds = roc_curve(PROBS, LABELS)
    assert thresholds[0] == float("inf")
    assert torch.allclose(thresholds[1:], torch.tensor([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05]))
    assert torch.allclose(fpr, torch.tensor([0, 0, 0, 1, 1, 2, 2, 4, 5, 6]) / 6)
    assert torch.allclose(tpr, torch.tensor([0, 1, 2, 2, 3, 3, 4, 4, 4, 4]) / 4)


def test_roc_curve_groups_tied_scores_into_one_point():
    scores = torch.tensor([0.5, 0.5, 0.5, 0.5])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    fpr, tpr, thresholds = roc_curve(scores, labels)
    assert len(thresholds) == 2
    assert torch.allclose(fpr, torch.tensor([0.0, 1.0]))
    assert torch.allclose(tpr, torch.tensor([0.0, 1.0]))


def test_roc_auc_on_the_toy_example():
    # 24 (AI, human) pairs, the AI track scores higher in 21 of them
    assert roc_auc(PROBS, LABELS) == pytest.approx(21 / 24)


def test_roc_auc_counts_ties_as_one_half():
    assert roc_auc(torch.tensor([0.5, 0.5]), torch.tensor([1.0, 0.0])) == pytest.approx(0.5)
    assert roc_auc(torch.tensor([0.7, 0.5, 0.5]), torch.tensor([1.0, 1.0, 0.0])) == pytest.approx(0.75)


def test_roc_auc_extremes():
    assert roc_auc(torch.tensor([0.9, 0.8, 0.1, 0.2]), torch.tensor([1.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert roc_auc(torch.tensor([0.1, 0.2, 0.9, 0.8]), torch.tensor([1.0, 1.0, 0.0, 0.0])) == pytest.approx(0.0)


def test_roc_auc_ignores_the_scale_of_the_scores():
    # logits or probabilities: only the order counts
    logits = torch.logit(PROBS)
    assert roc_auc(logits, LABELS) == pytest.approx(21 / 24)
    assert roc_auc(3 * PROBS + 1, LABELS) == pytest.approx(roc_auc(PROBS, LABELS))


def test_roc_auc_is_the_area_under_the_roc_curve():
    generator = torch.Generator().manual_seed(0)
    labels = (torch.arange(300) % 3 == 0).float()
    scores = (torch.randn(300, generator=generator) + labels).round(decimals=1)
    fpr, tpr, _ = roc_curve(scores, labels)
    assert roc_auc(scores, labels) == pytest.approx(torch.trapezoid(tpr, fpr).item(), abs=1e-6)


def test_threshold_at_fpr():
    # humans at 0.7, 0.4, 0.2, 0.2, 0.1, 0.05: one human out of six at or above 0.4 is too many for 10 %
    assert threshold_at_fpr(PROBS, LABELS, max_fpr=0.1) == pytest.approx(0.8)
    assert threshold_at_fpr(PROBS, LABELS, max_fpr=0.2) == pytest.approx(0.6)
    assert threshold_at_fpr(PROBS, LABELS, max_fpr=0.4) == pytest.approx(0.3)
    assert threshold_at_fpr(PROBS, LABELS, max_fpr=1.0) == pytest.approx(0.05)


def test_threshold_at_fpr_keeps_the_false_positive_rate():
    generator = torch.Generator().manual_seed(1)
    labels = (torch.arange(2000) % 2).float()
    scores = torch.randn(2000, generator=generator) + 2 * labels
    for max_fpr in (0.001, 0.01, 0.05):
        threshold = threshold_at_fpr(scores, labels, max_fpr)
        _, fp, tn, _ = confusion_counts(scores, labels, threshold)
        assert fp / (fp + tn) <= max_fpr
        # the next score below would break the target: the threshold is as low as it can be
        lower = scores[scores < threshold].max()
        _, fp, tn, _ = confusion_counts(scores, labels, lower.item())
        assert fp / (fp + tn) > max_fpr


def test_threshold_at_fpr_zero_is_above_every_human():
    threshold = threshold_at_fpr(PROBS, LABELS, max_fpr=0.0)
    assert threshold > 0.7
    assert confusion_counts(PROBS, LABELS, threshold)[1] == 0


def toy_scores(n_ai: int, n_human: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.cat([torch.ones(n_ai), torch.zeros(n_human)])
    scores = torch.randn(n_ai + n_human, generator=generator) + labels
    return scores, labels


def test_bootstrap_keeps_the_number_of_ai_and_human_tracks():
    scores, labels = toy_scores(30, 70)
    low, high = bootstrap_ci(scores, labels, lambda s, y: y.sum().item(), n_resamples=200)
    assert (low, high) == (30.0, 30.0)


def test_bootstrap_of_a_perfect_detector_is_a_single_point():
    labels = torch.cat([torch.ones(20), torch.zeros(20)])
    scores = labels + 0.01 * torch.arange(40)
    assert bootstrap_ci(scores, labels, roc_auc, n_resamples=200) == (pytest.approx(1.0), pytest.approx(1.0))


def test_bootstrap_interval_of_a_mean_matches_the_normal_approximation():
    scores, labels = toy_scores(400, 400)
    ai_scores = scores[labels == 1]
    mean, sem = ai_scores.mean().item(), ai_scores.std().item() / 400**0.5
    low, high = bootstrap_ci(
        scores,
        labels,
        lambda s, y: s[y == 1].mean().item(),
        n_resamples=2000,
        generator=torch.Generator().manual_seed(0),
    )
    assert low < mean < high
    assert (high - low) == pytest.approx(2 * 1.96 * sem, rel=0.15)


def test_bootstrap_level_and_sample_size():
    scores, labels = toy_scores(100, 100)
    wide = bootstrap_ci(scores, labels, roc_auc, n_resamples=500, generator=torch.Generator().manual_seed(0))
    narrow = bootstrap_ci(
        scores, labels, roc_auc, n_resamples=500, level=0.5, generator=torch.Generator().manual_seed(0)
    )
    assert wide[0] < narrow[0] <= narrow[1] < wide[1]
    big_scores, big_labels = toy_scores(1600, 1600)
    big = bootstrap_ci(big_scores, big_labels, roc_auc, n_resamples=300, generator=torch.Generator().manual_seed(0))
    # 16 times more tracks: an interval about 4 times narrower
    assert (big[1] - big[0]) < (wide[1] - wide[0]) / 2.5


def test_bootstrap_is_reproducible_with_a_generator():
    scores, labels = toy_scores(50, 50)
    first = bootstrap_ci(scores, labels, roc_auc, n_resamples=300, generator=torch.Generator().manual_seed(3))
    again = bootstrap_ci(scores, labels, roc_auc, n_resamples=300, generator=torch.Generator().manual_seed(3))
    other = bootstrap_ci(scores, labels, roc_auc, n_resamples=300, generator=torch.Generator().manual_seed(4))
    assert first == again
    assert first != other
    assert all(type(bound) is float for bound in first)
