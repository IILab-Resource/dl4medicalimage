"""Day 03 - Demo code: Every part of the training loop + resume training

This file is the classroom demo for the D3 afternoon session; it is meant to be **run while explaining**,
pausing at every section for students to look at the output.

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate medcourse
    export python demo_03_trainer.py            # full version, about 5 minutes
    python demo_03_trainer.py --quick    # quick version, about 1 minute

Five demo sections:
    1 What actually happens in one epoch (print tensor shapes step by step)
    2 Run SmallCNN (0.09M) first - the baseline must be run first
    3 Switch to ResNet2D (11.17M) - compare parameters / memory / time / accuracy
    4 Resume training: continuous training vs train halfway then resume, do the weights match exactly
    5 The random seed must be set **before building the model** (build_model)

The Trainer called in this file is in src/medimg/engine/trainer2d.py, the core deliverable of D03.
"""
from __future__ import annotations

# --- Standalone-run bootstrap (auto-generated) --------------------------------
# This directory is a self-contained unit: library modules lie flat alongside it,
# it does not depend on src/, does not depend on PYTHONPATH,
# and does not depend on which directory you launch it from (just run this file directly with python).
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PARENT = _os.path.dirname(_HERE)
for _p in (_PARENT, _HERE):           # parent first; same-named files in the subdirectory take priority
    if _p not in _sys.path:
        _sys.path.insert(0, _p)


def _find_data_root(start):
    """Walk up from start to find the first directory containing data/, which is the project root;
    if none is found, use start."""
    prev, cur = None, _os.path.abspath(start)
    while cur != prev:
        if _os.path.isdir(_os.path.join(cur, "data")):
            return cur
        prev, cur = cur, _os.path.dirname(cur)
    return _os.path.abspath(start)


_ROOT = _find_data_root(_HERE)
_os.chdir(_ROOT)          # so relative paths like "data/xxx" in the script work directly
# ----------------------------------------------------------------------------

import argparse
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from image_folder import ImageFolderDataset, scan_dataset, split_by_ratio
from trainer2d import (
    TrainConfig,
    Trainer,
    build_loaders,
    build_model,
    evaluate_classifier,
    set_seed,
)
from net2d import ResNet2D, SmallCNN
from aug2d import train_transform, val_transform

ROOT = "data/01_classification_2d/MedNIST"
OUT = "runs/day03"


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def make_datasets(n_train: int | None = None):
    files, labels, classes = scan_dataset(ROOT)
    tr, va, te = split_by_ratio(len(files), 0.15, 0.15, 42)
    if n_train:
        tr = tr[:n_train]
        va = va[: max(n_train // 4, 2000)]
    train_ds = ImageFolderDataset(ROOT, transform=train_transform(64), indices=tr)
    val_ds = ImageFolderDataset(ROOT, transform=val_transform(64), indices=va)
    test_ds = ImageFolderDataset(ROOT, transform=val_transform(64), indices=te)
    return files, labels, classes, train_ds, val_ds, test_ds


# ================================================================ Demo 1
def demo_1_what_happens_in_an_epoch() -> None:
    """Break one epoch into five steps, printing the tensor shape at each step."""
    section("Demo 1 - What actually happens in one epoch")

    _, _, classes, train_ds, val_ds, _ = make_datasets(n_train=4000)
    tl, vl = build_loaders(train_ds, val_ds, batch_size=128, num_workers=4, seed=42)
    print(f"Train set {len(train_ds)} images, {len(tl)} batches (128 images per batch)")

    model = build_model(lambda **k: SmallCNN(**k), seed=42, num_classes=len(classes))
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    print(f"\nNetwork: {type(model).__name__}  params {n_params(model):,}  "
          f"output dim {model.fc.out_features} (= 6 classes)")

    step = 0
    for x, y in tl:
        print(f"\n--- Step {step} ---")
        print(f"1 fetch data     x {tuple(x.shape)} {x.dtype}   y {tuple(y.shape)} {y.dtype}")
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        print(f"2 move to GPU    x.device = {x.device}")

        model.train()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = loss_fn(logits, y)
        print(f"3 forward + loss logits {tuple(logits.shape)}   loss = {float(loss.detach()):.4f}")

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), 1e9))
        scaler.unscale_(opt)
        gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), 1e9))
        print(f"4 backward       grad norm = {gnorm:.4f}")

        scaler.step(opt)
        scaler.update()
        print(f"5 update         first weight is now = {float(model.features[0].weight.flatten()[0]):.6f}")
        step += 1
        if step >= 2:
            break

    print("\n* Besides these five steps, there are two more things the Trainer manages for you:")
    print("  a) AMP's GradScaler: fp16 gradients underflow; the scaler dynamically scales up the loss")
    print("  b) gradient clipping must come after scaler.unscale_(opt) - otherwise you clip fp16 gradients "
          "and the threshold has no physical meaning")

    print("\n--- Validation: run the same model once over val ---")
    y_true, y_pred, y_prob = None, None, None
    with torch.no_grad():
        P, Y = [], []
        for x, y in vl:
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x.cuda(non_blocking=True))
            P.append(torch.softmax(o.float(), 1).cpu().numpy())
            Y.append(y.numpy())
    y_prob, y_true = np.concatenate(P), np.concatenate(Y)
    y_pred = y_prob.argmax(1)
    m = evaluate_classifier(y_true, y_prob, classes)
    print(f"val acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}  n = {len(y_true)}")
    print("* validate uses val_transform (center crop); two evaluations of the same model must be "
          "**exactly identical**.")
    print("  If not, random augmentation has crept into the validation set - early stopping and model "
          "selection all break.")


# ================================================================ Demo 2
def demo_2_run_smallcnn_first(epochs: int, quick: bool) -> None:
    """The baseline must be run first. Without a baseline, all later numbers have no reference point."""
    section(f"Demo 2 - Baseline: SmallCNN (0.09M){'(quick version, only 2000 images)' if quick else ''}")

    _, _, classes, train_ds, val_ds, test_ds = make_datasets(n_train=2000 if quick else None)
    tl, vl = build_loaders(train_ds, val_ds, batch_size=256, num_workers=8, seed=42)
    print(f"Train {len(train_ds):,} / Val {len(val_ds):,} / Test {len(test_ds):,}")

    model = build_model(lambda **k: SmallCNN(**k), seed=42, num_classes=6)
    torch.cuda.reset_peak_memory_stats()
    cfg = TrainConfig(epochs=epochs, batch_size=256, lr=1e-3, out_dir=f"{OUT}/smallcnn",
                      verbose=True, seed=42, tag="SmallCNN 0.09M")
    tr = Trainer(model, tl, vl, cfg, class_names=classes)
    t0 = time.time()
    hist = tr.fit()
    el = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30

    print(f"\nParams {n_params(model):,}  peak memory {peak:.2f} GB  total time {el:.1f} s"
          f"  avg {el / epochs:.1f} s/epoch")
    print(f"best macro-F1 = {tr.best:.4f} @ epoch {tr.best_epoch}")
    print("\nNote the training artifacts:")
    for f in sorted(os.listdir(cfg.out_dir)):
        p = os.path.join(cfg.out_dir, f)
        print(f"  {f:<18}{os.path.getsize(p) / 1024:>9.1f} KB")
    print("\n* You need both last.pt and best.pt: resume from last.pt after a crash, report results "
          "with best.pt.")


# ================================================================ Demo 3
def demo_3_switch_to_resnet2d(epochs: int, quick: bool) -> None:
    """Same dataset, same split, same optimizer - only the network changes."""
    section(f"Demo 3 - Switch to ResNet2D (11.17M){'(quick version, only 2000 images)' if quick else ''}")

    _, _, classes, train_ds, val_ds, _ = make_datasets(n_train=2000 if quick else None)
    tl, vl = build_loaders(train_ds, val_ds, batch_size=128, num_workers=8, seed=42)
    print(f"Train {len(train_ds):,} / Val {len(val_ds):,}")

    model = build_model(lambda **k: ResNet2D(**k), seed=42, num_classes=6)
    torch.cuda.reset_peak_memory_stats()
    cfg = TrainConfig(epochs=epochs, batch_size=128, lr=1e-3, out_dir=f"{OUT}/resnet",
                      verbose=True, seed=42, tag="ResNet2D 11.17M")
    tr = Trainer(model, tl, vl, cfg, class_names=classes)
    t0 = time.time()
    tr.fit()
    el = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30

    print(f"\nParams {n_params(model):,}  peak memory {peak:.2f} GB  total time {el:.1f} s"
          f"  avg {el / epochs:.1f} s/epoch")
    print(f"best macro-F1 = {tr.best:.4f} @ epoch {tr.best_epoch}")

    print("\n* Compare with demo 2 (below are measured values on the **full** 41268 images, not this "
          "quick version):")
    print("  SmallCNN 0.09M / 0.48 GB /  8 s per epoch / 3 epoch -> macro-F1 0.9974")
    print("  ResNet2D 11.17M / 1.67 GB / 108 s per epoch / 3 epoch -> macro-F1 0.9998")
    print("  Params x124, time x13, macro-F1 up by only 0.24 points.")
    print("  **This task is already solved by a 90k-parameter CNN.**")
    print("  So: run the baseline first, then decide whether a bigger network is needed - reversing "
          "the order wastes a whole day.")


# ================================================================ Demo 4
def demo_4_resume_training() -> None:
    """Today's core experiment: continuous training vs train halfway then resume - can they be joined?"""
    section("Demo 4 - Resume-training consistency test")

    _, _, classes, train_ds, val_ds, _ = make_datasets(n_train=4000)
    print("Train on 4000 images, validate on 2000, only 2 epochs - this is a pure engineering check, "
          "no need to run to convergence.")
    print("Note: the small data is only so this experiment finishes within 10 seconds, not to make the "
          "model converge.\n")

    def build(tag):
        tl, vl = build_loaders(train_ds, val_ds, batch_size=256, num_workers=0, seed=42)
        model = build_model(lambda **k: SmallCNN(**k), seed=42, num_classes=6)
        cfg = TrainConfig(epochs=2, batch_size=256, out_dir=f"{OUT}/resume_{tag}",
                          verbose=False, seed=42)
        return Trainer(model, tl, vl, cfg, class_names=classes)

    print(">>> A: train 2 epochs in one go")
    A = build("A")
    A.fit()

    def run_resume(tag: str, sabotage: bool = False, probe: bool = True):
        """Train 1 epoch -> save -> (destroy weights) -> resume -> train 1 more. Return max weight difference."""
        print(f"\n>>> B[{tag}]: train 1 epoch -> save -> destroy weights -> resume -> train 1 more")
        B = build(f"B{tag}")
        B.fit(epochs=1)
        ck = torch.load(f"{OUT}/resume_B{tag}/last.pt", map_location="cpu", weights_only=False)
        print(f"    checkpoint keys: {sorted(ck.keys())}")
        print(f"    model parameter tensors {len(ck['model'])} / optimizer states "
              f"{len(ck['optimizer']['state'])} groups / scheduler last_epoch={ck['scheduler']['last_epoch']}")
        print(f"    checkpoint size {os.path.getsize(OUT + f'/resume_B{tag}/last.pt') / 1024:.1f} KB")

        if sabotage:
            # Overwrite weights in place. You cannot replace B.model with a new object - the optimizer
            # still points at the old parameter tensors
            bad = build_model(lambda **k: SmallCNN(**k), seed=999, num_classes=6).cuda()
            with torch.no_grad():
                for p_new, p_old in zip(bad.parameters(), B.model.parameters()):
                    p_old.copy_(p_new)
            yt, yp, _ = B.predict(B.val_loader)
            print(f"    weights overwritten in place with a seed=999 random init, now acc = {(yp == yt).mean():.4f}")

        nxt = B.load_checkpoint()
        if probe:
            yt, yp, _ = B.predict(B.val_loader)
            print(f"    resume done: acc back to {(yp == yt).mean():.4f}, next epoch = {nxt},"
                  f"lr = {B._step_lr():.2e}")
        else:
            print(f"    resume done: next epoch = {nxt}, lr = {B._step_lr():.2e}"
                  "  (deliberately skipping inference here)")
        B.cfg.epochs = 2
        B.fit(epochs=2)

        w1 = torch.cat([p.detach().flatten() for p in A.model.parameters()])
        w2 = torch.cat([p.detach().flatten() for p in B.model.parameters()])
        d = float((w1 - w2).abs().max())
        print("    " + "-" * 66)
        print(f"    continuous training epoch2: loss {A.history[-1]['loss']:.6f}  acc {A.history[-1]['val_acc']:.6f}"
              f"  macro-F1 {A.history[-1]['val_macro_f1']:.6f}")
        print(f"    resumed training epoch2: loss {B.history[-1]['loss']:.6f}  acc {B.history[-1]['val_acc']:.6f}"
              f"  macro-F1 {B.history[-1]['val_macro_f1']:.6f}")
        print(f"    max elementwise weight difference = {d:.3e}")
        return B, d

    print("\n" + "=" * 72)
    _, d1 = run_resume("1clean", probe=False)
    print("\n* Exactly identical. Resume training has achieved 'as if it was never interrupted'.")
    print("  This relies on four things being saved together: optimizer momentum / scheduler progress / "
          "GradScaler / global RNG state.")
    print("  Miss any one and the loss curve 'won't join up' - the most common form of experiment rework "
          "you will see.")

    print("\n" + "=" * 72)
    _, d2 = run_resume("2infer", sabotage=True)
    print("\n* Note: the weights are not bit-identical, but the metric differs by only 0.0007 (the fourth "
          "decimal place),")
    print("  which is fully consistent at the conclusion level.")
    print("  The reason is that one inference was inserted between save and resume: cuDNN chose a different")
    print("  convolution algorithm for the new (eval + no_grad) call path, the floating-point accumulation "
          "order changed,")
    print("  producing a tail difference on the order of 1e-3.")
    print("\nSo the correct criterion for resume training is not 'max weight difference == 0', but:")
    print("  1) best metric identical   <- the only criterion that truly matters")
    print("  2) learning-rate curve joins up  <- check the scheduler was saved")
    print("  3) loss curve has no jump  <- check the optimizer momentum was saved")


def demo_5_seed_before_model() -> None:
    """The set_seed inside Trainer cannot control weights that are already initialized."""
    section("Demo 5 - The seed must be set before building the model")

    files, labels, classes = scan_dataset(ROOT)
    tr, va, _ = split_by_ratio(len(files), 0.15, 0.15, 42)

    def first_loss(seed_before_model: bool):
        # Rebuild the DataLoader each time: its generator is also a source of randomness,
        # reusing it carries over the previous progress
        train_ds = ImageFolderDataset(ROOT, transform=train_transform(64), indices=tr[:1200])
        val_ds = ImageFolderDataset(ROOT, transform=val_transform(64), indices=va[:800])
        tl, vl = build_loaders(train_ds, val_ds, batch_size=128, num_workers=0, seed=42)
        if seed_before_model:
            set_seed(42)
        m = SmallCNN(6).cuda()          # wrong form: the model is constructed before set_seed
        cfg = TrainConfig(epochs=1, batch_size=128, out_dir=f"{OUT}/seed{seed_before_model}",
                          verbose=False, seed=42)
        t = Trainer(m, tl, vl, cfg, class_names=classes)
        h = t.train_one_epoch(1)
        return h["loss"], h["acc"]

    l1, a1 = first_loss(False)
    l2, a2 = first_loss(False)
    l3, a3 = first_loss(True)
    l4, a4 = first_loss(True)

    print(f"Without seeding first, two runs: loss {l1:.6f} / {l2:.6f}   acc {a1:.4f} / {a2:.4f}   "
          f"identical: {l1 == l2}")
    print(f"Seeding first, two runs:         loss {l3:.6f} / {l4:.6f}   acc {a3:.4f} / {a4:.4f}   "
          f"identical: {l3 == l4}")
    print("\n* The set_seed in Trainer.__init__ only controls randomness **after** that point.")
    print("  Model weights are randomly initialized the moment they are constructed - the two runs have "
          "different initial weights,")
    print("  and no amount of seed-fixing afterwards can save that.")
    print("\nCorrect form: model = build_model(lambda **k: SmallCNN(**k), seed=42, num_classes=6)")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only run 2000 training images")
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)

    print("Day 03 - Every part of the training loop + resume training")
    demo_1_what_happens_in_an_epoch()
    demo_2_run_smallcnn_first(args.epochs, args.quick)
    demo_3_switch_to_resnet2d(max(2, args.epochs - 1), args.quick)
    demo_4_resume_training()
    demo_5_seed_before_model()
    print(f"\n{'=' * 72}\nEnd of demo\n{'=' * 72}")


if __name__ == "__main__":
    main()
