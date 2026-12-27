"""类别不平衡的损失函数 -- day04 唯一新增的代码。

同目录下的 cls_loss.py 是 day03 的原样拷贝,里面已经实现好了:

    WeightedCrossEntropy   加权交叉熵(最基础的一种重加权)
    FocalLoss              难样本聚焦
    LabelSmoothing         标签平滑

本文件不重复实现它们,只做两件事:

  1. 新加两种针对不平衡的损失:
       ClassBalancedLoss   Class-Balanced Loss(Cui et al., CVPR 2019)
       LDAMLoss            LDAM Loss(Cao et al., NeurIPS 2019)
  2. 提供从标签统计类别权重的小工具:
       class_weights            w ∝ 1/n_c        (加权交叉熵用)
       effective_num_weights    w ∝ 1/有效样本数  (CB Loss 用)

扩展任务:见 README「扩展:自己去找更多的损失」。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cls_loss import FocalLoss, LabelSmoothing, WeightedCrossEntropy  # noqa: F401  复用 day03

__all__ = [
    # 复用 day03 的
    "WeightedCrossEntropy", "FocalLoss", "LabelSmoothing",
    # 本日新增的
    "ClassBalancedLoss", "LDAMLoss",
    "class_weights", "effective_num_weights",
]


# ============================================================== Helpers

def class_weights(labels, normalize: bool = True) -> np.ndarray:
    """按 1/类别样本数 计算权重:少数类权重大,多数类权重小。

    Args:
        labels: 训练集每个样本的标签(list 或 np.ndarray)
        normalize: True 时归一化到均值 1,不改变损失的整体尺度
    """
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=int(labels.max()) + 1).astype(np.float64)
    w = 1.0 / np.maximum(counts, 1)
    if normalize:
        w = w / w.mean()
    return w


def effective_num_weights(counts, beta: float = 0.999, normalize: bool = True) -> np.ndarray:
    """Class-Balanced 的有效样本数倒数: w_c ∝ (1-β) / (1-β^{n_c})。

    β=0 时退化为不加权;β→1 时退化为 1/n(完全均衡)。
    """
    counts = np.asarray(counts, dtype=np.float64)
    eff = (1.0 - beta ** counts) / (1.0 - beta)
    w = 1.0 / np.maximum(eff, 1e-12)
    if normalize:
        w = w / w.mean()
    return w


# ============================================================== Losses

class ClassBalancedLoss(nn.Module):
    """Class-Balanced Loss(Cui et al., CVPR 2019)。

    一个类的"有效样本数"不是 n_c,而是 E_c = (1 - β^{n_c}) / (1 - β);
    权重 w_c ∝ 1/E_c。样本越多,权重越小;β 越大,对少数类补偿越强。

    和简单 1/n 加权的区别:1/n 假设"每个样本提供的信息量相同",
    CB 认为同类样本越多、边际信息越少(β 控制这个假设的强度)。

    Args:
        counts: 每个类别的训练样本数
        beta:   0 < β < 1;常用 0.9(温和)/ 0.99 / 0.999(强)
        normalize: 权重归一化到均值 1
    """

    def __init__(self, counts, beta: float = 0.999, normalize: bool = True):
        super().__init__()
        w = effective_num_weights(counts, beta, normalize)
        self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))

    def forward(self, logits, target):
        return F.cross_entropy(logits, target, weight=self.w)


class LDAMLoss(nn.Module):
    """LDAM Loss(Cao et al., NeurIPS 2019)。

    训练时给每个类别的 logit 减去一个间隔 m_c,类别越稀有间隔越大:
        m_c ∝ n_c^{-1/4},  最稀有的类间隔 = max_m

    直觉:要求少数类"分得比多数类更开"才算分对。
    注意:间隔只作用于训练(真实类别那一项);推理时模型结构不变。

    Args:
        counts: 每个类别的训练样本数
        max_m:  最稀有类别的间隔,常用 0.5
        scale:  logit 放大倍数,常用 30(间隔本来很小,需要放大才有效)
    """

    def __init__(self, counts, max_m: float = 0.5, scale: float = 30.0):
        super().__init__()
        counts = np.asarray(counts, dtype=np.float64)
        m = 1.0 / np.sqrt(np.sqrt(np.maximum(counts, 1.0)))
        m = m * (max_m / m.max())
        self.register_buffer("m", torch.as_tensor(m, dtype=torch.float32))
        self.scale = scale

    def forward(self, logits, target):
        one_hot = torch.zeros_like(logits)
        one_hot.scatter_(1, target.view(-1, 1), 1.0)
        adjusted = logits - one_hot * self.m[target].unsqueeze(1)
        return F.cross_entropy(self.scale * adjusted, target)
