"""Image-level metrics."""
import math

import numpy as np
from scipy.stats import rankdata


def threshold_at_recall(bad_scores: np.ndarray, recall: float) -> float:
    """Largest threshold t with recall = mean(bad >= t) >= `recall` (images with score >= t are flagged)."""
    s = np.sort(bad_scores)[::-1]
    k = math.ceil(recall * len(s) - 1e-9)  # number of bad images that must be detected
    return float(s[k - 1])


def fpr_at_threshold(good_scores: np.ndarray, t: float) -> float:
    return float(np.mean(good_scores >= t))


def auroc(good_scores: np.ndarray, bad_scores: np.ndarray) -> float:
    """Full image-level AUROC (Mann-Whitney U, ties count 1/2); bad = positive class."""
    n0, n1 = len(good_scores), len(bad_scores)
    ranks = rankdata(np.concatenate([good_scores, bad_scores]))
    return float((ranks[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))
