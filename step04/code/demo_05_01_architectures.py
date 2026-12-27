"""Day 05-01 -- 九大 CNN 架构巡礼:从 LeNet 到 ConvNeXt

day03 的数据/扩增/训练器/指标原样复用(见 README「复用与新增」),
本日新增:arch_zoo.py(九个架构)与 model_stats.py(参数量/计算量)。

运行:

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate medcourse
    python demo_05_01_architectures.py            # 完整版
    python demo_05_01_architectures.py --quick    # 快速版(更少数据)
    python demo_05_01_architectures.py --skip-train   # 只看度量和时间线

五段演示:

    1 度量先行:特征图尺寸、感受野、参数量、计算量怎么手算
    2 时间线:九个架构逐个出场,每个解决了上一代的什么问题
    3 公平对比:同一数据、同一训练器,五维指标一起看
    4 消融:每次只动一个设计,看它到底值多少
    5 结论:给定场景怎么选架构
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
import contextlib
import io
import os
import shutil
import time

import torch
import torch.nn as nn

from arch_zoo import ARCHS, ConvBNReLU, ConvNeXt, ConvNeXtBlock, DenseNet, EfficientNet, GoogLeNet, LeNet, MobileNet, ResNet
from aug2d import train_transform, val_transform          # 复用 day03
from image_folder import ImageFolderDataset, scan_dataset, split_by_ratio   # 复用 day03
from model_stats import count_flops, count_params
from trainer2d import (TrainConfig, Trainer, build_loaders, build_model,   # 复用 day03
                       evaluate_classifier)

ROOT = "data/01_classification_2d/MedNIST"
OUT = "runs/day05-01"

FILES, LABELS, CLASSES = scan_dataset(ROOT)
TR_IDX, VA_IDX, TE_IDX = split_by_ratio(len(FILES), 0.15, 0.15, 42)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def mflops(model: nn.Module) -> float:
    return count_flops(model, (1, 1, 64, 64)) / 1e6


def train_quiet(trainer: Trainer, epochs: int | None = None) -> None:
    """训练,但把 Trainer 的日志吞掉(演示表格更干净)。"""
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.fit(epochs)


# ================================================================ Demo 1
def demo_1_measure_first() -> None:
    section("Demo 1 - 度量先行:尺寸、感受野、参数量、计算量")

    print("1) 特征图尺寸  H' = floor((H + 2P - K) / S) + 1")
    conv = nn.Conv2d(1, 8, 3, stride=2, padding=1)
    y = conv(torch.randn(1, 1, 64, 64))
    print(f"   64x64, k=3, s=2, p=1  ->  手算 {((64 + 2 - 3) // 2) + 1}  实测 {y.shape[-1]}")

    print("\n2) 感受野  RF = RF + (K - 1) x 之前所有 stride 之积")
    layers = [("conv5x5", 5, 1), ("avgpool2", 2, 2), ("conv5x5", 5, 1), ("avgpool2", 2, 2)]
    rf, stride = 1, 1
    for name, k, s in layers:
        rf += (k - 1) * stride
        stride *= s
        print(f"   {name:<10} 后: 感受野 {rf:>2}, 累计 stride {stride}")
    print(f"   -> LeNet 最后每个特征点其实「看到」 {rf}x{rf} 像素(输入是 64x64)")
    print("   3 层 3x3 的感受野 = 7,和 1 层 7x7 相同,但参数更少、非线性更多(见 Demo 4-G)")

    print("\n3) 参数量:Conv(64->128, k=3) + BN(128)")
    hand = 64 * 128 * 9 + 128 * 2
    m = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128))
    print(f"   手算 64*128*9 + 128*2 = {hand:,}   代码 {count_params(m):,}")

    print("\n4) 计算量(乘加 MACs),同一个 32->64 通道、64x64 输出:")
    cases = [
        ("普通 3x3", nn.Conv2d(32, 64, 3, padding=1)),
        ("depthwise 3x3", nn.Conv2d(32, 32, 3, padding=1, groups=32)),
        ("pointwise 1x1", nn.Conv2d(32, 64, 1)),
    ]
    for name, layer in cases:
        print(f"   {name:<16} {count_flops(layer, (1, 32, 64, 64)) / 1e6:>8.2f} M")
    print("   -> 普通 3x3 约等于 depthwise + pointwise 之和的 8 倍:这就是 MobileNet 的出发点")


# ================================================================ Demo 2
def demo_2_timeline() -> None:
    section("Demo 2 - 时间线:九个架构,每个都解决上一代的一个问题")

    print(f"{'年份':<6}{'架构':<12}{'参数量':>10}{'MACs':>10}   它解决了什么")
    for name, cls in ARCHS.items():
        m = cls(num_classes=len(CLASSES))
        print(f"{m.year:<6}{name:<12}{count_params(m):>10,}{mflops(m):>9.1f}M   {m.idea}")

    print("\n先看最老和最新的两个模型的结构(读代码时对照):")
    print(f"\n--- LeNet ---\n{LeNet(num_classes=6)}")
    print(f"\n--- ConvNeXtBlock(dim=32) ---\n{ConvNeXtBlock(32)}")


# ================================================================ 训练数据
def make_loaders(n_train: int, n_val: int):
    tr = ImageFolderDataset(ROOT, train_transform(64), TR_IDX[:n_train])
    va = ImageFolderDataset(ROOT, val_transform(64), VA_IDX[:n_val])
    return build_loaders(tr, va, batch_size=128, num_workers=8, seed=42)


def _fit_and_score(model, tl, vl, tag: str, epochs: int) -> dict:
    cfg = TrainConfig(epochs=epochs, batch_size=128, out_dir=f"{OUT}/{tag}",
                      verbose=False, seed=42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer = Trainer(model, tl, vl, cfg, class_names=CLASSES)
    train_quiet(trainer)
    sec = (time.time() - t0) / epochs
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    yt, _, prob = trainer.predict(vl)
    m = evaluate_classifier(yt, prob, CLASSES)
    return {"params": count_params(model), "macs": mflops(model),
            "peak": peak, "sec": sec, "acc": m["acc"], "f1": m["macro_f1"]}


# ================================================================ Demo 3
def demo_3_train_compare(epochs: int, quick: bool) -> None:
    n_train, n_val = (2000, 1000) if quick else (6000, 2000)
    section(f"Demo 3 - 公平对比({n_train} 训练 / {n_val} 验证,{epochs} epoch)")

    tl, vl = make_loaders(n_train, n_val)
    print("为了九个模型都能跑完,这里只用数据的子集;真实报告用完整数据 + 测试集(只评一次)。\n")

    rows = []
    for name, cls in ARCHS.items():
        model = build_model(lambda **k: cls(**k), seed=42, num_classes=len(CLASSES))
        r = _fit_and_score(model, tl, vl, name, epochs)
        rows.append((name, r))

    print(f"{'架构':<12}{'参数量':>10}{'MACs':>9}{'显存GB':>8}{'s/epoch':>9}{'acc':>8}{'macro-F1':>10}")
    for name, r in rows:
        print(f"{name:<12}{r['params']:>10,}{r['macs']:>8.1f}M{r['peak']:>8.2f}"
              f"{r['sec']:>9.2f}{r['acc']:>8.4f}{r['f1']:>10.4f}", flush=True)

    rank = sorted(rows, key=lambda x: x[1]["f1"], reverse=True)
    print("\nmacro-F1 排名: " + " > ".join(f"{n}({r['f1']:.4f})" for n, r in rank))

    print("\n诚实地说,这张表里最值得看的不是排名:")
    print("  - 参数量最少的 DenseNet,计算量却比 MobileNet 高:params 和 MACs 是两回事")
    print("  - ResNet 的 MACs 最高,因为它在 64x64 全分辨率上堆了太多卷积")
    print("  - MedNIST 很简单,精度都接近饱和 -- 差异要放到更难的数据集上才有意义")


# ================================================================ Demo 4
def demo_4_ablations(quick: bool) -> None:
    n_train, n_val = (1200, 600) if quick else (3000, 1500)
    section(f"Demo 4 - 消融:每次只动一个设计({n_train} 训练 / 3 epoch)")

    tl, vl = make_loaders(n_train, n_val)

    def compare(title: str, pairs) -> None:
        print(f"\n{title}")
        for tag, make in pairs:
            model = build_model(make, seed=42, num_classes=len(CLASSES))
            r = _fit_and_score(model, tl, vl, f"ablate_{tag}", epochs=3)
            print(f"   {tag:<26}{r['params']:>10,}{r['macs']:>8.1f}M{r['f1']:>10.4f}", flush=True)

    print(f"{'':<29}{'参数量':>10}{'MACs':>9}{'macro-F1':>10}")
    compare("A. ResNet:有 / 无残差捷径(退化问题)",
            [("有 shortcut", lambda **k: ResNet(**k)),
             ("无 shortcut", lambda **k: ResNet(use_shortcut=False, **k))])

    compare("B. GoogLeNet:有 / 无 1x1 瓶颈",
            [("有 1x1 瓶颈", lambda **k: GoogLeNet(**k)),
             ("无 1x1 瓶颈", lambda **k: GoogLeNet(bottleneck=False, **k))])

    compare("C. MobileNet:depthwise / 普通卷积",
            [("depthwise 3x3", lambda **k: MobileNet(**k)),
             ("普通 3x3", lambda **k: MobileNet(depthwise=False, **k))])

    compare("D. ConvNeXt:GELU + LN / ReLU + BN",
            [("GELU + LayerNorm", lambda **k: ConvNeXt(**k)),
             ("ReLU + BatchNorm", lambda **k: ConvNeXt(use_gelu=False, use_ln=False))])

    compare("E. EfficientNet:同样的'加预算',加在哪里?",
            [("基线", lambda **k: EfficientNet(**k)),
             ("只加深 x2", lambda **k: EfficientNet(depth_mult=2.0, **k)),
             ("只加宽 x1.5", lambda **k: EfficientNet(width_mult=1.5, **k)),
             ("复合缩放", lambda **k: EfficientNet(depth_mult=1.5, width_mult=1.25, **k))])

    print("\nF. 分辨率也是一种'预算':同一个模型,输入越大,MACs 涨得比像素数还快")
    m = ConvNeXt(num_classes=len(CLASSES))
    for size in (32, 48, 64, 96):
        print(f"   输入 {size:>2}x{size:<2}:  MACs {count_flops(m, (1, 1, size, size)) / 1e6:>8.1f} M")

    print("\nG. 为什么用 3x3 堆叠而不是大核?感受野都是 7:")
    stack = nn.Sequential(ConvBNReLU(32, 32), ConvBNReLU(32, 32), ConvBNReLU(32, 32))
    big = ConvBNReLU(32, 32, 7)
    print(f"   3 层 3x3:  params {count_params(stack):>7,}  MACs {count_flops(stack, (1, 32, 64, 64)) / 1e6:>7.1f}M")
    print(f"   1 层 7x7:  params {count_params(big):>7,}  MACs {count_flops(big, (1, 32, 64, 64)) / 1e6:>7.1f}M")

    print("\nH. DenseNet:growth rate 越大,拼接出的通道越多")
    for g in (4, 8, 12):
        m = DenseNet(growth=g, num_classes=len(CLASSES))
        print(f"   growth {g:>2}:  params {count_params(m):>8,}  MACs {mflops(m):>8.1f}M")

    print("\n* 注意:MedNIST + 3 epoch 太简单,消融的精度差异很多在噪声范围内(甚至方向相反,")
    print("  比如这里的 shortcut)。消融正确的读法是:先看参数量/计算量的确定变化,")
    print("  精度只在差别明显、且多个 seed 都一致时才下结论。")


# ================================================================ Demo 5
def demo_5_conclusion() -> None:
    section("Demo 5 - 结论:给定场景怎么选")
    print("""架构演化史,其实是三个问题的答案:

    能不能更深?      残差连接(ResNet)、拼接复用(DenseNet)
    能不能更省?      1x1 瓶颈(GoogLeNet)、深度可分离(MobileNet)、MBConv(EfficientNet)
    能不能更会用特征? 多尺度(Inception)、大核 + 现代设计(ConvNeXt)

怎么为一个新任务选架构:
    1) 先跑 LeNet 级别的基线 -- 小数据上它经常就够了
    2) 数据少:参数少的模型(DenseNet / MobileNet / 小 ResNet)+ 强扩增
    3) 边缘设备:MobileNet / EfficientNet(depthwise,低 MACs)
    4) 服务器、追求精度:ResNet / VGG 级别,再加宽加深
    5) 永远用五维表说话:params / MACs / 显存 / 时间 / macro-F1""")
    print("\n下一课(day05-02):注意力 -- SE、CBAM,以及把它们加回 MBConv。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="更少数据、更快")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--skip-train", action="store_true", help="只跑度量和时间线,不训练")
    args = ap.parse_args()

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)

    print("Day 05-01 - 九大 CNN 架构:从 LeNet 到 ConvNeXt")
    demo_1_measure_first()
    demo_2_timeline()
    if not args.skip_train:
        demo_3_train_compare(args.epochs, args.quick)
        demo_4_ablations(args.quick)
    demo_5_conclusion()
    print(f"\n{'=' * 78}\nEnd of demo\n{'=' * 78}")


if __name__ == "__main__":
    main()
