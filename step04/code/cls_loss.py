"""Classification losses and metrics - all implemented from scratch.

Teaching points (stage-one D4):
  - the differences and use cases of cross entropy / weighted cross entropy / Focal Loss
  - why ROC-AUC misleads under extreme imbalance and PR-AUC should be used instead
  - metrics must be computed at the **correct** aggregation level (classification at the sample level,
    segmentation at the case level)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCrossEntropy(nn.Module):
    """Weighted cross entropy - the first solution to class imbalance.

    Giving minority classes larger weights is equivalent to "misclassifying a minority-class sample
    costs more".
    """

    def __init__(self, weights=None):
        super().__init__()
        self.register_buffer("w", None if weights is None else torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, logits, target):
        return F.cross_entropy(logits, target, weight=self.w)


class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017).

    FL(p) = -(1-p_t)^gamma * log(p_t)

    The larger gamma is, the more the weights of already-correct easy samples are suppressed,
    and gradients concentrate on hard and minority-class samples - this is the second solution to
    imbalance.
    """

    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("w", None if weight is None else torch.as_tensor(weight, dtype=torch.float32))

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class LabelSmoothing(nn.Module):
    """Label smoothing: change the one-hot target to [1-eps, eps/(C-1), ...].

    Prevents the model from becoming overconfident on the training set; has a measured benefit on
    small datasets.
    """

    def __init__(self, eps: float = 0.1):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        c = logits.size(1)
        return F.cross_entropy(logits, target, label_smoothing=self.eps)


# ================================================================ Metrics

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def binary_scores(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    """Derive all metrics from the confusion matrix of a binary classification task."""
    y_pred = (y_score >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": prec, "recall": rec, "f1": f1, "specificity": spec,
        "accuracy": (tp + tn) / max(len(y_true), 1),
    }


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC, implemented with the rank-sum formula (equivalent to averaging over all thresholds).

    WARNING: under extreme imbalance it looks overly optimistic - always check PR-AUC.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos, n_neg = int(y_true.sum()), int((1 - y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score), dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # handle ties: average rank for equal scores
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """PR-AUC (with step integration). More discriminative than ROC-AUC when positives are rare."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    order = np.argsort(-y_score)
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(y_true.sum()), 1)
    # step integration
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Macro-averaged F1: compute F1 for each class and then average.

    With class imbalance, **macro-F1 is more meaningful than accuracy** -
    the majority class dominates accuracy, and you can get high accuracy while getting all
    minority classes completely wrong.
    """
    f1s = []
    for c in range(num_classes):
        m = y_true == c
        if m.sum() == 0:
            continue
        tp = int((m & (y_pred == c)).sum())
        fp = int((~m & (y_pred == c)).sum())
        fn = int((m & (y_pred != c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def topk_accuracy(logits, target, ks=(1, 3)) -> dict:
    """Top-k accuracy. MedNIST has only 6 classes, so Top-3 is a meaningful reference."""
    maxk = max(ks)
    _, pred = logits.topk(maxk, 1, True, True)
    correct = pred.eq(target.view(-1, 1))
    out = {}
    for k in ks:
        out[f"top{k}"] = float(correct[:, :k].any(1).float().mean())
    return out
