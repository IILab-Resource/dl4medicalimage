"""Day 05-02 -- 卷积注意力:SE / ECA / CBAM / scSE / Coord / SimAM,以 ResNet 为底座。

数据/扩增/训练器/指标复用 day03 的四个文件,model_stats 复用 day05-01 的版本;
本日新增:attention.py、resnet_attn.py(只内联所需的一小块 ConvBNReLU,不再拷贝 arch_zoo)。

运行:

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate medcourse
    python demo_05_02_attention.py             # 完整版
    python demo_05_02_attention.py --quick     # 快速版
    python demo_05_02_attention.py --skip-train  # 只看结构,不训练

五段演示:

    1 注意力地图:六个模块,各自在看什么(参数量/计算量)
    2 机制解剖:SE 只看通道,空间注意力才看位置
    3 公平对比:ResNet 基线 + 六种注意力
    4 消融:插入位置 / SE 压缩比 / CBAM 双池化 / MBConv 加 SE
    5 可视化:注意力在看哪里 + 结论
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

import numpy as np
import torch
from PIL import Image

from attention import ATTENTIONS, SE, SpatialAttention
from aug2d import train_transform, val_transform          # 复用 day03
from image_folder import ImageFolderDataset, scan_dataset, split_by_ratio   # 复用 day03
from model_stats import count_flops, count_params
from resnet_attn import ResNetAttn, TinyMBConvNet
from trainer2d import (TrainConfig, Trainer, build_loaders, build_model,   # 复用 day03
                       evaluate_classifier)

ROOT = "data/01_classification_2d/MedNIST"
OUT = "runs/day05-02"

FILES, LABELS, CLASSES = scan_dataset(ROOT)
TR_IDX, VA_IDX, TE_IDX = split_by_ratio(len(FILES), 0.15, 0.15, 42)

ATTN_KIND = {"se": "通道", "eca": "通道", "cbam": "通道+空间",
             "scse": "通道+空间", "coord": "通道+空间", "simam": "无参数"}


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def mflops(model) -> float:
    return count_flops(model, (1, 1, 64, 64)) / 1e6


def train_quiet(trainer: Trainer, epochs: int | None = None) -> None:
    """训练,但把 Trainer 的日志吞掉(演示表格更干净)。"""
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.fit(epochs)


# ================================================================ Demo 1
def demo_1_attention_map() -> None:
    section("Demo 1 - 注意力地图:六个模块,各自在看什么")

    x = torch.randn(1, 64, 64, 64)
    print(f"{'模块':<8}{'类型':<12}{'参数量':>8}{'MACs':>8}   一句话")
    for name, cls in ATTENTIONS.items():
        m = cls(64)
        y = m(x)
        assert y.shape == x.shape
        idea = (cls.__doc__ or "").strip().splitlines()[0].split("--")[-1].strip()
        print(f"{name:<8}{ATTN_KIND[name]:<12}{count_params(m):>8,}"
              f"{count_flops(m, (1, 64, 64, 64)) / 1e6:>7.2f}M   {idea}", flush=True)

    print("\n* 所有模块都保持形状不变:(1, 64, 64, 64) -> (1, 64, 64, 64)")
    print("  注意力不做降维,只做「重标定」-- 所以可以插在任何卷积之后。")

    print("\nSE 的压缩比 r 只影响参数量(2C²/r):")
    for r in (4, 8, 16, 32):
        print(f"   C=64, r={r:<3} SE 参数 {count_params(SE(64, r)):>6,}")


# ================================================================ Demo 2
def demo_2_mechanism() -> None:
    section("Demo 2 - 机制解剖:SE 只看通道,空间注意力才看位置")

    se = SE(8, r=4)
    x = torch.rand(1, 8, 16, 16)
    perm = torch.randperm(16 * 16)
    xs = x.view(1, 8, -1)[:, :, perm].view(1, 8, 16, 16)   # 同一批像素,打乱空间位置

    with torch.no_grad():
        ga = se.fc(x.mean((2, 3)))
        gb = se.fc(xs.mean((2, 3)))
        print("把像素随机打乱(每个通道的平均值不变):")
        print(f"  SE 门控向量的最大差 = {float((ga - gb).abs().max()):.2e}   <- ≈0(浮点误差):SE 不在乎位置")

        sa = SpatialAttention()

        def smap(t):
            return torch.sigmoid(sa.conv(torch.cat([t.mean(1, keepdim=True), t.amax(1, keepdim=True)], 1)))

        print(f"  空间注意力图的最大差 = {float((smap(x) - smap(xs)).abs().max()):.4f}   <- 非 0:空间分支看位置")
    print("\n* 这就是注意力设计的两条轴:")
    print("  - 通道轴:GAP 之后「哪个特征重要」,便宜但丢位置(SE、ECA)")
    print("  - 空间轴:「哪里重要」,贵一点(CBAM 的 spatial、sSE)")
    print("  - Coordinate Attention 两者都要:沿 H、W 分别池化,位置信息不丢")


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
    yt, _, prob = trainer.predict(vl)
    m = evaluate_classifier(yt, prob, CLASSES)
    return {"params": count_params(model), "macs": mflops(model),
            "sec": sec, "acc": m["acc"], "f1": m["macro_f1"]}


# ================================================================ Demo 3
def demo_3_compare(epochs: int, quick: bool) -> dict:
    n_train, n_val = (2000, 1000) if quick else (6000, 2000)
    section(f"Demo 3 - 公平对比:ResNet + 六种注意力({n_train} 训练 / {n_val} 验证,{epochs} epoch)")

    tl, vl = make_loaders(n_train, n_val)
    base_params = count_params(ResNetAttn(attn="none", num_classes=len(CLASSES)))
    print("同一模型、同一划分、同一学习率,只换注意力。\n")

    rows, models = [], {}
    for name in ["none", *ATTENTIONS.keys()]:
        model = build_model(lambda name=name, **k: ResNetAttn(attn=name, **k),
                            seed=42, num_classes=len(CLASSES))
        r = _fit_and_score(model, tl, vl, f"attn_{name}", epochs)
        rows.append((name, r))
        models[name] = model

    print(f"{'注意力':<8}{'新增参数':>10}{'总参数':>10}{'MACs':>9}{'s/epoch':>9}{'macro-F1':>10}")
    for name, r in rows:
        print(f"{name:<8}{r['params'] - base_params:>10,}{r['params']:>10,}"
              f"{r['macs']:>8.1f}M{r['sec']:>9.2f}{r['f1']:>10.4f}", flush=True)

    print("\n* MedNIST 很简单,精度接近饱和 -- 差异在小数点后几位时属于噪声。")
    print("  真正确定的信息是左边的开销:注意力只增加很少的参数和计算。")
    return models


# ================================================================ Demo 4
def demo_4_ablations(quick: bool) -> None:
    n_train, n_val = (1200, 600) if quick else (3000, 1500)
    section(f"Demo 4 - 消融:每次只动一个设计({n_train} 训练 / 3 epoch)")

    tl, vl = make_loaders(n_train, n_val)

    def score(tag: str, make, epochs: int = 3) -> None:
        model = build_model(make, seed=42, num_classes=len(CLASSES))
        r = _fit_and_score(model, tl, vl, f"ablate_{tag}", epochs)
        print(f"   {tag:<28}{r['params']:>10,}{r['macs']:>8.1f}M{r['f1']:>10.4f}", flush=True)

    print(f"{'':<31}{'参数量':>10}{'MACs':>9}{'macro-F1':>10}")

    print("\nA. 插入位置(以 SE 为例)")
    for pos in ("inside", "after", "stem"):
        score(f"pos = {pos}", lambda pos=pos, **k: ResNetAttn(attn="se", pos=pos, **k))

    print("\nB. SE 压缩比 r:只影响参数量,几乎不影响 MACs")
    base_p = count_params(ResNetAttn(attn="none", num_classes=len(CLASSES)))
    for r in (4, 8, 16, 32):
        m = ResNetAttn(attn="se", r=r, num_classes=len(CLASSES))
        print(f"   r = {r:<4}SE 新增参数 {count_params(m) - base_p:>8,}   总参数 {count_params(m):>10,}")

    print("\nC. CBAM 通道分支:avg + max / 只用 avg")
    score("avg + max", lambda **k: ResNetAttn(attn="cbam", **k))
    score("只用 avg", lambda **k: ResNetAttn(attn="cbam", attn_kwargs={"use_max": False}, **k))

    print("\nD. MBConv 里加 SE(EfficientNet 原版)")
    score("MBConv 无 SE", lambda **k: TinyMBConvNet(use_se=False, **k))
    score("MBConv + SE", lambda **k: TinyMBConvNet(use_se=True, **k))

    print("\n* 消融的正确读法:参数/MACs 的变化是确定的,可以直接下结论;")
    print("  精度差异在这份简单数据上多半是噪声,要在多个 seed、更难的任务上重复才可信。")


# ================================================================ Demo 5
def demo_5_visualize_and_conclude(model) -> None:
    section("Demo 5 - 可视化:注意力在看哪里?以及结论")

    if model is not None:
        model.eval()
        target = model.blocks[0].attn          # 第一个 CBAM
        captured = {}
        h = target.sa.conv.register_forward_hook(
            lambda m, i, o: captured.__setitem__("sa", o.detach()))

        device = next(model.parameters()).device
        cell, rows = 128, []
        with torch.no_grad():
            for idx in VA_IDX[:3]:
                pil = Image.open(FILES[idx]).convert("L")
                model(val_transform(64)(pil).unsqueeze(0).to(device))
                mask = torch.sigmoid(captured["sa"])[0, 0].cpu().numpy()
                rows.append((pil, mask))
        h.remove()

        canvas = Image.new("RGB", (cell * 2, cell * len(rows)), "white")
        for row, (pil, mask) in enumerate(rows):
            orig = pil.resize((cell, cell), Image.BICUBIC)
            base = np.asarray(orig, dtype=np.float32) / 255.0
            m = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
            m_img = Image.fromarray((m * 255).astype(np.uint8)).resize((cell, cell), Image.BICUBIC)
            ma = np.asarray(m_img, dtype=np.float32) / 255.0
            rgb = np.stack([np.clip(base * 0.4 + ma * 0.8, 0, 1), base * 0.6, base * 0.6], -1)
            canvas.paste(orig.convert("RGB"), (0, row * cell))
            canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)), (cell, row * cell))

        path = os.path.join(OUT, "attn_maps.png")
        canvas.save(path)
        print(f"左列 = 原图,右列 = CBAM 空间注意力(红色越强越关注)。已保存: {path}")
        print("* 注意力图 ≠ 解释:它只说明模型在这里加了权,不代表它「看到了病灶」。")

    print("\n结论:")
    print("  1) 注意力非常便宜:SE 在 ResNet 上只增加很少的参数,这是它流行的原因")
    print("  2) 通道注意力(SE/ECA)选「什么特征」,空间注意力(CBAM/sSE)选「哪里」,")
    print("     Coordinate Attention 两者兼顾且保留位置")
    print("  3) 简单数据上精度差异多是噪声,不要把「加了注意力涨 0.1 点」当成结论")
    print("  4) 注意力图可以作为调试工具,但不能直接当作临床解释")
    print("  5) 值得加注意力的场景:数据充足、判别依赖局部结构(病灶)、通道/位置确有冗余")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="更少数据、更快")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--skip-train", action="store_true", help="只看结构和机制,不训练")
    args = ap.parse_args()

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)

    print("Day 05-02 - 卷积注意力:SE / ECA / CBAM / scSE / Coord / SimAM")
    demo_1_attention_map()
    demo_2_mechanism()
    models = {}
    if not args.skip_train:
        models = demo_3_compare(args.epochs, args.quick)
        demo_4_ablations(args.quick)
    demo_5_visualize_and_conclude(models.get("cbam"))
    print(f"\n{'=' * 78}\nEnd of demo\n{'=' * 78}")


if __name__ == "__main__":
    main()
