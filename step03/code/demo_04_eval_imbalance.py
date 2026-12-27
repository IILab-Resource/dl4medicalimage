"""Day 04 -- 类别不平衡:accuracy 骗人、重加权、以及一场公平的损失对比。

day04 的数据/模型/训练器都是 day03 代码的原样拷贝(见 README「复用与新增」);
本日唯一新增的代码是 losses_imbalance.py。

运行:

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate medcourse
    python demo_04_eval_imbalance.py           # 完整版,约 3 分钟
    python demo_04_eval_imbalance.py --quick   # 快速版,约 1 分钟

四段演示:

    1 accuracy 相同的两个模型,可以差多少      (不训练)
    2 制造不平衡:训练集下采样,验证/测试保持真实分布
    3 一场公平的对比:基线 / 加权采样 / 加权CE / Focal / CB / LDAM
    4 怎么选 + 扩展任务:自己去找更多的损失
"""
from __future__ import annotations

# --- 独立运行的引导:自动向上查找 data/ 目录 -----------------------------------
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))


def _find_data_root(start):
    """从 start 向上找第一个包含 data/ 的目录,作为项目根;找不到就用 start。"""
    prev, cur = None, _os.path.abspath(start)
    while cur != prev:
        if _os.path.isdir(_os.path.join(cur, "data")):
            return cur
        prev, cur = cur, _os.path.dirname(cur)
    return _os.path.abspath(start)


_ROOT = _find_data_root(_HERE)
_os.chdir(_ROOT)          # 脚本里的 "data/xxx" 相对路径直接可用
# ----------------------------------------------------------------------------

import argparse
import os
import shutil

import numpy as np

from aug2d import train_transform, val_transform          # day03
from cls_loss import FocalLoss, WeightedCrossEntropy, macro_f1   # day03
from image_folder import ImageFolderDataset, scan_dataset, split_by_ratio   # day03
from losses_imbalance import ClassBalancedLoss, LDAMLoss, class_weights    # day04(本日新增)
from net2d import SmallCNN                               # day03
from trainer2d import TrainConfig, Trainer, build_loaders, build_model, evaluate_classifier   # day03

ROOT = "data/01_classification_2d/MedNIST"
OUT = "runs/day04"
RARE = "BreastMRI"       # 拿来制造不平衡的类别
RARE_TRAIN_N = 400       # 训练集里只留这么多张(真实有 6000+)


def section(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ================================================================ 数据划分
FILES, LABELS, CLASSES = scan_dataset(ROOT)
TR_IDX, VA_IDX, TE_IDX = split_by_ratio(len(FILES), 0.15, 0.15, 42)


def _cls_of(i: int) -> str:
    return os.path.basename(os.path.dirname(FILES[i]))


def _sub(idx, cls, n=None):
    """从 idx 中挑出某一类的索引,最多取 n 张(固定 RandomState(0),保证每次运行一致)。"""
    sub = [i for i in idx if _cls_of(i) == cls]
    if n is None or n >= len(sub):
        return sub
    rs = np.random.RandomState(0)
    return [sub[i] for i in rs.choice(len(sub), n, replace=False)]


def imbalanced_train_indices(rare_n=RARE_TRAIN_N):
    """训练集:少数类下采样到 rare_n 张,其余类别不动。"""
    return _sub(TR_IDX, RARE, rare_n) + [i for i in TR_IDX if _cls_of(i) != RARE]


# ================================================================ Demo 1
def demo_1_accuracy_can_lie() -> None:
    section("Demo 1 - 同样 accuracy,可以是完全不同的模型")

    yt = np.array([0] * 95 + [1] * 5)          # 95 个多数类 + 5 个少数类
    cases = [
        ("A:少数类全错", np.array([0] * 95 + [0] * 5)),
        ("B:多数类错 5 张,少数类全对", np.array([1] * 5 + [0] * 90 + [1] * 5)),
    ]
    print(f"{'场景':<24}{'accuracy':>10}{'macro-F1':>10}{'少数类召回':>12}")
    for desc, yp in cases:
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        print(f"{desc:<24}{(yt == yp).mean():>10.4f}{macro_f1(yt, yp, 2):>10.4f}"
              f"{tp / max(tp + fn, 1):>12.4f}")

    print("\n* 两个模型 accuracy 都是 0.95,但 A 的少数类召回是 0 -- 少数类一个都没认出来。")
    print("  急诊分诊里,A 意味着 5 张真正急症的片子全部漏掉。")
    print("  结论:**accuracy、macro-F1、少数类召回必须一起看**。")


# ================================================================ Demo 2
def demo_2_make_imbalance() -> None:
    section("Demo 2 - 制造不平衡:训练集下采样,验证/测试保持真实分布")

    tr_idx = imbalanced_train_indices()
    tr_ds = ImageFolderDataset(ROOT, transform=None, indices=tr_idx)
    va_ds = ImageFolderDataset(ROOT, transform=None, indices=VA_IDX)
    te_ds = ImageFolderDataset(ROOT, transform=None, indices=TE_IDX)

    print(f"{'类别':<12}{'训练集':>8}{'验证集':>8}{'测试集':>8}")
    for c in CLASSES:
        print(f"{c:<12}{tr_ds.class_counts()[c]:>8}{va_ds.class_counts()[c]:>8}"
              f"{te_ds.class_counts()[c]:>8}")
    tr_counts = [tr_ds.class_counts()[c] for c in CLASSES]
    print(f"\n训练集不平衡比例 1 : {max(tr_counts) / min(tr_counts):.1f}")
    print("* 只动训练集:验证/测试保持真实分布,否则评估分数代表不了真实世界。")
    print("  这就是临床上「训练时少见,看病时必须认得」的形态。")


# ================================================================ Demo 3
def demo_3_loss_compare(epochs: int, quick: bool) -> None:
    rare_n = 200 if quick else RARE_TRAIN_N
    section(f"Demo 3 - 一场公平的对比(少数类训练样本 {rare_n} 张,{epochs} epoch)")

    tr_ds = ImageFolderDataset(ROOT, train_transform(64), imbalanced_train_indices(rare_n))
    va_ds = ImageFolderDataset(ROOT, val_transform(64), VA_IDX)
    te_ds = ImageFolderDataset(ROOT, val_transform(64), TE_IDX)
    _, te_ld = build_loaders(tr_ds, te_ds, batch_size=256, num_workers=4, seed=42)

    counts = np.array([tr_ds.class_counts()[c] for c in CLASSES])
    w = class_weights(tr_ds.labels)

    # 本日对比的全部"手段":加一行就是加一个实验(扩展任务在这里加)
    zoo = [
        ("CE(基线)", False, None, "不处理不平衡"),
        ("加权采样器", True, None, "改数据分布(day03 已有)"),
        ("加权CE", False, WeightedCrossEntropy(w.tolist()), "w ∝ 1/n_c"),
        ("Focal(γ=2)", False, FocalLoss(gamma=2.0), "(1-p)^γ 聚焦难样本"),
        ("CB(β=0.999)", False, ClassBalancedLoss(counts, beta=0.999), "w ∝ 1/有效样本数"),
        ("LDAM", False, LDAMLoss(counts, max_m=0.5, scale=30.0), "少数类间隔更大"),
    ]

    def run(tag: str, sampler: bool, loss_fn):
        tl, vl = build_loaders(tr_ds, va_ds, batch_size=128, num_workers=8,
                               seed=42, class_balanced=sampler)
        model = build_model(lambda **k: SmallCNN(**k), seed=42, num_classes=len(CLASSES))
        cfg = TrainConfig(epochs=epochs, batch_size=128, out_dir=f"{OUT}/{tag}",
                          verbose=False, seed=42)
        trainer = Trainer(model, tl, vl, cfg, loss_fn=loss_fn, class_names=CLASSES)
        trainer.fit()
        return trainer.predict(te_ld)

    print(f"{'手段':<16}{'acc':>8}{'macroF1':>9}{'rareF1':>9}{'召回':>9}   说明", flush=True)
    rows = []
    for tag, sampler, loss_fn, note in zoo:
        yt, _, prob = run(tag, sampler, loss_fn)
        m = evaluate_classifier(yt, prob, CLASSES)          # day03 的评估函数
        rare = next(r for r in m["per_class"] if r["cls"] == RARE)
        rows.append((tag, rare["f1"]))
        print(f"{tag:<16}{m['acc']:>8.4f}{m['macro_f1']:>9.4f}{rare['f1']:>9.4f}"
              f"{rare['recall']:>9.4f}   {note}", flush=True)

    best = max(rows, key=lambda r: r[1])
    print(f"\n少数类 F1 最高: {best[0]} ({best[1]:.4f})")
    print("\n* 看结论的方法,而不是抄结论:")
    print("  - 先比 macro-F1 和少数类召回,再看 accuracy")
    print("  - 只改一个变量:同一模型、同一划分、同一学习率、同一 epoch 数")
    print("  - 不同数据集/不同不平衡比例下,排名会变 -- 所以要在自己的数据上跑一遍")


# ================================================================ Demo 4
def demo_4_how_to_choose() -> None:
    section("Demo 4 - 怎么选,以及扩展任务")

    print("""怎么选(从便宜到贵):
  1) 先换指标:macro-F1 + 少数类召回 + 混淆矩阵,不要只看 accuracy
  2) 再调阈值:训练照常,阈值在验证集上扫描(急诊场景偏好高召回)
  3) 再试加权:加权采样器 或 加权CE / CB(两者效果通常接近,选改动小的)
  4) 最后试 Focal / LDAM:当少数类不仅"少",而且"难"时才有额外收益

四条纪律:
  - 一次只改一个变量,否则说不清收益来自哪里
  - 验证/测试集保持原始分布,绝不重采样
  - 阈值在验证集上选,选定后锁死,测试集只评一次
  - 报告里必须同时给出:混淆矩阵 + 每类 F1 + 少数类召回 + 阈值""")

    print("""
扩展任务:自己去找更多的损失
  在 losses_imbalance.py 里再实现至少一个新损失,然后:
    1. 在 demo_3 的 zoo 列表里加一行(一行就是一个实验)
    2. 重跑,把新的一行填进自己的对比表
    3. 回答:它在什么情况下赢?在什么情况下输?为什么?

  候选(自己查论文,读懂公式再实现):
    Logit Adjustment / Balanced Softmax -- 按类别先验平移 logit
      (注意:这类方法推理时也要一起调整,否则评估是错的!)
    GHM Loss                            -- 按梯度密度加权
    Seesaw Loss                         -- 分类别调节惩罚
    Equalization Loss                   -- 抑制对尾部类别的惩罚
    Asymmetric Loss                     -- 解耦正负样本
    Poly Loss                           -- CE + 多项式修正项
    LDAM-DRW                            -- LDAM + 延迟重加权训练计划

  验收标准:macro-F1 与少数类召回都报出来,且只能改一个变量。""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="少量数据、少 epoch 的快速版")
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)

    print("Day 04 - 类别不平衡:评估、重加权损失与实测对比")
    demo_1_accuracy_can_lie()
    demo_2_make_imbalance()
    demo_3_loss_compare(max(1, args.epochs // 2) if args.quick else args.epochs, args.quick)
    demo_4_how_to_choose()
    print(f"\n{'=' * 74}\nEnd of demo\n{'=' * 74}")


if __name__ == "__main__":
    main()
