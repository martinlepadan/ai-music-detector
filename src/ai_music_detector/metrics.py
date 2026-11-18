from collections.abc import Callable

import torch


def confusion_counts(probs: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> tuple[int, int, int, int]:
    """(tp, fp, tn, fn) of the decision `probs >= threshold` (AI) against the 0/1 labels (1. = AI)."""
    pred_ai = probs >= threshold
    tp = (pred_ai & (labels == 1)).sum()
    fp = (pred_ai & (labels == 0)).sum()
    tn = ((pred_ai == 0) & (labels == 0)).sum()
    fn = ((pred_ai == 0) & (labels == 1)).sum()

    return int(tp), int(fp), int(tn), int(fn)


def precision_recall_f1(
    probs: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5
) -> tuple[float, float, float]:
    """Precision, recall and F1 of the AI class at `threshold`. A ratio whose denominator is 0 counts as 0."""
    tp, fp, _, fn = confusion_counts(probs, labels, threshold)
    precision = tp / (tp + fp) if tp + fp != 0 else 0.0
    recall = tp / (tp + fn) if tp + fn != 0 else 0.0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else 0.0

    return precision, recall, f1_score


def roc_curve(scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """False and true positive rates of the decision `scores >= t`, and the thresholds t.

    The thresholds are +inf, then every distinct score from the highest to the lowest: the curve starts at
    (0, 0) and ends at (1, 1), with one point per distinct score.
    """
    thresholds = torch.cat([torch.tensor([float("inf")]), scores.unique(sorted=True).flip(0)])
    over = scores[None, :] >= thresholds[:, None]
    is_ai, is_human = labels.bool(), ~labels.bool()
    return (over & is_human).sum(dim=1) / is_human.sum(), (over & is_ai).sum(dim=1) / is_ai.sum(), thresholds


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Probability that an AI track scores higher than a human track, ties counting one half.

    This is the area under the ROC curve.
    """
    ai_scores = scores[labels == 1]
    human_scores = scores[labels == 0]

    diffs = ai_scores[:, None] - human_scores[None, :]
    ai_higher = (diffs > 0).float().sum().item()
    equal = (diffs == 0).float().sum().item() / 2
    return (ai_higher + equal) / (len(ai_scores) * len(human_scores))


def threshold_at_fpr(scores: torch.Tensor, labels: torch.Tensor, max_fpr: float) -> float:
    """Lowest of the thresholds of `roc_curve` whose false positive rate is at most `max_fpr`."""
    fpr, _, thresholds = roc_curve(scores, labels)
    return thresholds[fpr <= max_fpr].min().item()


def bootstrap_ci(  # noqa: PLR0913
    scores: torch.Tensor,
    labels: torch.Tensor,
    metric: Callable[[torch.Tensor, torch.Tensor], float],
    *,
    n_resamples: int = 1000,
    level: float = 0.95,
    generator: torch.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval of `metric(scores, labels)` at confidence `level`.

    Each of the `n_resamples` resamples draws, with replacement, as many AI tracks as there are among the AI
    tracks, and as many human tracks among the human ones.
    """
    scores_ai = scores[labels == 1]
    scores_human = scores[labels == 0]
    stats = []
    for _ in range(n_resamples):
        idx_ai = torch.randint(
            len(scores_ai),
            (len(scores_ai),),
            generator=generator,
        )
        idx_human = torch.randint(
            len(scores_human),
            (len(scores_human),),
            generator=generator,
        )
        sampled_scores = torch.cat([scores_ai[idx_ai], scores_human[idx_human]])
        sampled_labels = torch.cat([torch.ones_like(scores_ai), torch.zeros_like(scores_human)])
        stats.append(metric(sampled_scores, sampled_labels))
    stats = torch.tensor(stats)
    high, low = level + (1 - level) / 2, (1 - level) / 2
    return stats.quantile(low).item(), stats.quantile(high).item()
