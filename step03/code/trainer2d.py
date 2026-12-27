"""2D classification trainer - the core deliverable of stage-one D03.

Write a Trainer from scratch, getting the five things of train / validate / save / resume / log right
in one go.
**On any day from D07-D30 that needs to train a 2D classification model, use this class directly.**

Key API (other days refer to this copy):

    set_seed(seed)                       -> None            fix randomness
    TrainConfig(...)                     -> config object   see fields below
    Trainer(model, train_loader, val_loader, cfg,
            loss_fn=None, class_names=None)
        .fit(epochs=None)                -> list[dict]      one history entry per epoch
        .train_one_epoch(epoch)          -> dict            training stats for a single epoch
        .validate(epoch=None)            -> dict            validation stats
        .predict(loader)                 -> (y_true, y_pred, y_prob)  triple, all np.ndarray
        .save_checkpoint(path=None, epoch=0, extra=None) -> str
        .load_checkpoint(path, strict=True) -> int          returns next_epoch
        .history / .out_dir / .ckpt_path / .log_path / .history_path
    build_loaders(train_ds, val_ds, batch_size=128, num_workers=8, seed=42,
                  class_balanced=False, class_weights=None) -> (train_loader, val_loader)
    evaluate_classifier(y_true, y_prob, class_names, threshold=None) -> dict

Five engineering decisions (each corresponds to a real pitfall you will hit):

    1. **The validation set must be completely deterministic**. val_loader always has shuffle=False,
       and is constructed by the caller with val_transform - never "helpfully" add random augmentation
       inside the Trainer.
    2. **The best model is saved by macro-F1, not by accuracy**.
       With class imbalance, accuracy is dominated by the majority class (see the macro_f1 comment in
       losses/cls_loss.py).
    3. **The checkpoint must contain optimizer and scheduler state**. If you only save
       model.state_dict(), after resume the learning-rate curve restarts from the top and the loss curve
       looks "disconnected" - that is the truth behind "resume training failed".
    4. **Save the RNG state**. To reproduce the same trajectory you must save the torch/numpy/python
       random states as well.
    5. **AMP uses torch.amp.GradScaler**, and gradient clipping must be done after unscale,
       otherwise you clip fp16 gradients and the threshold has no physical meaning.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cls_loss import confusion_matrix, macro_f1, roc_auc, topk_accuracy

__all__ = [
    "TrainConfig",
    "Trainer",
    "build_loaders",
    "build_model",
    "evaluate_classifier",
    "set_seed",
]


# ==================================================================== Randomness

def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fix the randomness of python / numpy / torch / cuda.

    Args:
        seed: random seed
        deterministic: True disables cudnn benchmark acceleration (reproducible but about 10-20% slower)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


# ==================================================================== Config

@dataclass
class TrainConfig:
    """Training configuration. All fields have defaults; the simplest use is TrainConfig()."""

    epochs: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    num_workers: int = 8
    seed: int = 42
    device: str = "cuda"
    amp: bool = True                 # mixed precision
    grad_clip: float = 0.0           # >0 enables gradient clipping (after unscale)
    scheduler: str = "cosine"        # none | step | cosine
    warmup_epochs: int = 0
    min_lr_ratio: float = 0.01       # cosine min lr = lr x this ratio
    step_size: int = 3
    gamma: float = 0.3
    label_smoothing: float = 0.0
    monitor: str = "macro_f1"        # metric used to decide best
    mode: str = "max"                # max (higher is better) | min
    out_dir: str = "runs/exp"
    save_every: int = 1              # save a checkpoint every N epochs
    verbose: bool = True
    tag: str = ""
    # record these extra fields into history for later plotting / report writing
    extra_log: Dict = field(default_factory=dict)

    def resolved_device(self) -> torch.device:
        return torch.device(self.device if torch.cuda.is_available() else "cpu")


def build_model(make_fn: Callable[..., nn.Module], seed: int = 42, **kwargs) -> nn.Module:
    """**Seed first, then construct the model** - the most easily missed step in reproducible training.

    The set_seed in Trainer.__init__ only controls randomness **after** that point;
    model weights are randomly initialized the moment they are constructed.
    Writing `model = SmallCNN(6)` directly and then building the Trainer gives different initial
    weights on two runs, and no amount of seed-fixing afterwards can save that.

        model = build_model(lambda **kw: SmallCNN(**kw), seed=42, num_classes=6)
    """
    set_seed(seed)
    return make_fn(**kwargs)


# ==================================================================== DataLoader

class _ListSampler(torch.utils.data.Sampler):
    """Wrap 'a list of indices' as a torch Sampler.

    dataset.image_folder.WeightedRandomSampler is a **callable object** (calling it once returns a
    batch of indices), not a Sampler subclass; but DataLoader's sampler= only accepts an iterable.
    Day04 of the course hits this pitfall, so it is wrapped here for you.
    """

    def __init__(self, indices):
        self.indices = list(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def build_loaders(
    train_ds,
    val_ds,
    batch_size: int = 128,
    num_workers: int = 8,
    seed: int = 42,
    shuffle_train: bool = True,
    class_balanced: bool = False,
    class_weights: Optional[Sequence[float]] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Build the train / val DataLoaders.

    Args:
        class_balanced: when True, put a class-balancing sampler on the training set
                        (using WeightedRandomSampler in dataset/image_folder.py).
                        **Applies to the training set only** - validation must reflect the real distribution.
        class_weights: when a list of class weights is passed, use weighted sampling instead
                       (choose one of class_weights or class_balanced)

    Returns:
        (train_loader, val_loader); val_loader always has shuffle=False
    """
    g = torch.Generator()
    g.manual_seed(seed)

    sampler = None
    if class_balanced or class_weights is not None:
        if not hasattr(train_ds, "labels"):
            raise ValueError("class_balanced requires train_ds to have a .labels attribute")
        if class_weights is None:
            # use the 1/count weighting logic of image_folder.WeightedRandomSampler
            from image_folder import WeightedRandomSampler

            idx = list(WeightedRandomSampler(list(train_ds.labels), seed=seed)())
            sampler = _ListSampler(idx)
        else:
            n = len(train_ds.labels)
            w = np.asarray(class_weights, dtype=np.float64) * n
            w = w / w.sum()
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.as_tensor(w[np.asarray(train_ds.labels)], dtype=torch.double),
                num_samples=n,
                replacement=True,
                generator=g,
            )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(shuffle_train and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        generator=g if sampler is None else None,
        persistent_workers=bool(num_workers),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,          # * never shuffle the validation set
        num_workers=max(2, num_workers // 2),
        pin_memory=True,
        persistent_workers=bool(num_workers),
    )
    return train_loader, val_loader


# ==================================================================== Evaluation

def evaluate_classifier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    threshold: Optional[float] = None,
) -> Dict:
    """Compute all metrics of a classification task from a probability matrix.

    Args:
        y_true: (N,) true labels, integers
        y_prob: (N, C) softmax probabilities
        threshold: threshold for argmax. None means predict the highest-probability class;
                   a float means use `y_prob[:, -1] >= threshold` for binary decision
                   (D4's "threshold shifting" relies on this). Default 0.5 uses the binary rule.

    Returns:
        dict containing acc / macro_f1 / weighted_f1 / per_class / confusion
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    c = len(class_names)

    if threshold is None:
        y_pred = y_prob.argmax(1)
    elif c == 2:
        # entry point for binary "threshold shifting": default 0.5 can be changed to any number
        y_pred = (y_prob[:, 1] >= threshold).astype(int)
    else:
        y_pred = y_prob.argmax(1)

    cm = confusion_matrix(y_true, y_pred, c)
    per_class = []
    for i, name in enumerate(class_names):
        m = y_true == i
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per_class.append({
            "cls": name, "support": int(m.sum()),
            "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
        })
    mf1 = float(np.mean([x["f1"] for x in per_class]))
    w_f1 = float(sum(x["f1"] * x["support"] for x in per_class) / max(int(cm.sum()), 1))

    out = {
        "acc": float((y_pred == y_true).mean()),
        "macro_f1": mf1,
        "weighted_f1": w_f1,
        "per_class": per_class,
        "confusion": cm.tolist(),
        "threshold": float(threshold) if threshold is not None else None,
    }
    # threshold-related metrics for binary classification
    if c == 2 and threshold is not None:
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out.update(tp=tp, fp=fp, tn=tn, fn=fn, precision=prec, recall=rec,
                   roc_auc=roc_auc(y_true, y_prob[:, 1]))
    return out


# ==================================================================== Trainer

class Trainer:
    """2D classification trainer.

    Args:
        model: nn.Module, forward takes (B, C, H, W) and returns (B, num_classes) logits
        train_loader / val_loader: return values of build_loaders
        cfg: TrainConfig
        loss_fn: optional, defaults to nn.CrossEntropyLoss with label smoothing
        class_names: list of class names, written into the checkpoint and evaluation report
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: TrainConfig,
        loss_fn: Optional[nn.Module] = None,
        class_names: Optional[Sequence[str]] = None,
    ):
        self.cfg = cfg
        self.device = cfg.resolved_device()
        set_seed(cfg.seed)
        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_names = list(class_names) if class_names else [
            str(i) for i in range(self._infer_num_classes())
        ]
        self.num_classes = len(self.class_names)

        self.loss_fn = (loss_fn or nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)).to(self.device)
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.sched = self._build_scheduler()
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(cfg.amp and self.device.type == "cuda")
        )

        self.history: List[Dict] = []
        self.start_epoch = 1
        self.best = -1.0 if cfg.mode == "max" else float("inf")
        self.best_epoch = 0

        os.makedirs(cfg.out_dir, exist_ok=True)
        self.out_dir = cfg.out_dir
        self.ckpt_path = os.path.join(cfg.out_dir, "last.pt")
        self.best_path = os.path.join(cfg.out_dir, "best.pt")
        self.log_path = os.path.join(cfg.out_dir, "log.txt")
        self.history_path = os.path.join(cfg.out_dir, "history.json")
        if cfg.tag:
            self.log(f"=== {cfg.tag} ===")

    # ---------------------------------------------------------- infrastructure
    def _infer_num_classes(self) -> int:
        last = getattr(self.model, "fc", None)
        if isinstance(last, nn.Linear):
            return last.out_features
        for m in self.model.modules():
            if isinstance(m, nn.Linear) and m.out_features > 1:
                return m.out_features
        raise ValueError("cannot infer the number of classes from model, pass class_names explicitly")

    def _build_scheduler(self):
        c = self.cfg
        if c.scheduler == "none":
            return None
        if c.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(self.opt, step_size=c.step_size, gamma=c.gamma)
        if c.scheduler == "cosine":
            main = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=max(c.epochs - c.warmup_epochs, 1), eta_min=c.lr * c.min_lr_ratio
            )
            if c.warmup_epochs > 0:
                warm = torch.optim.lr_scheduler.LinearLR(
                    self.opt, start_factor=0.05, total_iters=c.warmup_epochs
                )
                return torch.optim.lr_scheduler.SequentialLR(
                    self.opt, [warm, main], milestones=[c.warmup_epochs]
                )
            return main
        raise ValueError(f"unknown scheduler: {c.scheduler}")

    def log(self, line: str) -> None:
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _step_lr(self) -> float:
        return float(self.opt.param_groups[0]["lr"])

    # ---------------------------------------------------------- one epoch
    def train_one_epoch(self, epoch: int) -> Dict:
        self.model.train()
        n = len(self.train_loader.dataset)
        running, seen, correct = 0.0, 0, 0
        t0 = time.time()
        for step, (x, y) in enumerate(self.train_loader):
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=(self.cfg.amp and self.device.type == "cuda")):
                out = self.model(x)
                loss = self.loss_fn(out, y)
            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip > 0:
                self.scaler.unscale_(self.opt)        # * unscale before clipping
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()

            running += float(loss.detach()) * y.size(0)
            correct += int((out.argmax(1) == y).sum())
            seen += y.size(0)
        return {
            "epoch": epoch, "split": "train",
            "loss": running / max(seen, 1), "acc": correct / max(seen, 1),
            "lr": self._step_lr(), "sec": round(time.time() - t0, 2), "n": seen,
        }

    @torch.no_grad()
    def validate(self, epoch: Optional[int] = None) -> Dict:
        """Run once over the validation set, returning loss + acc + macro-F1 + full confusion matrix."""
        self.model.eval()
        run, seen = 0.0, 0
        P, Y = [], []
        for x, y in self.val_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=(self.cfg.amp and self.device.type == "cuda")):
                out = self.model(x)
                loss = nn.functional.cross_entropy(out.float(), y)
            run += float(loss.detach()) * y.size(0)
            seen += y.size(0)
            P.append(torch.softmax(out.float(), 1).cpu().numpy())
            Y.append(y.cpu().numpy())
        prob = np.concatenate(P) if P else np.zeros((0, self.num_classes), np.float32)
        m = evaluate_classifier(np.concatenate(Y) if Y else np.zeros(0, int), prob, self.class_names)
        m.update(epoch=epoch, split="val", loss=run / max(seen, 1), n=int(seen))
        return m

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run over any DataLoader, returning (y_true, y_pred, y_prob).

        y_prob is the post-softmax (N, C); D4's ROC-AUC / PR-AUC / threshold sweeps all need it.
        """
        self.model.eval()
        P, Y = [], []
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=(self.cfg.amp and self.device.type == "cuda")):
                out = self.model(x)
            P.append(torch.softmax(out.float(), dim=1).cpu().numpy())
            Y.append(np.asarray(y))
        if not P:
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, self.num_classes), np.float32)
        prob = np.concatenate(P)
        return np.concatenate(Y), prob.argmax(1), prob

    # ---------------------------------------------------------- training loop
    def fit(self, epochs: Optional[int] = None) -> List[Dict]:
        total = epochs if epochs is not None else self.cfg.epochs
        self.log(f"# Training started: model={type(self.model).__name__} epochs={total} "
                 f"train_n={len(self.train_loader.dataset)} val_n={len(self.val_loader.dataset)} "
                 f"classes={self.class_names} device={self.device}")
        for epoch in range(self.start_epoch, total + 1):
            tr = self.train_one_epoch(epoch)
            va = self.validate(epoch)
            if self.sched is not None:
                self.sched.step()
            rec = {**tr, "val_loss": va["loss"], "val_acc": va["acc"],
                   "val_macro_f1": va["macro_f1"], "val_weighted_f1": va["weighted_f1"]}
            rec.update(self.cfg.extra_log)
            self.history.append(rec)

            if self.cfg.verbose:
                self.log(
                    f"epoch {epoch:>3}/{total}  lr {tr['lr']:.2e}  "
                    f"train loss {tr['loss']:.4f} acc {tr['acc']:.4f}  |  "
                    f"val loss {va['loss']:.4f} acc {va['acc']:.4f} "
                    f"macroF1 {va['macro_f1']:.4f}  ({tr['sec']:.1f}s)"
                )

            improved = (va[self.cfg.monitor] > self.best if self.cfg.mode == "max"
                        else va[self.cfg.monitor] < self.best)
            if improved:
                self.best = va[self.cfg.monitor]
                self.best_epoch = epoch
                self.save_checkpoint(self.best_path, epoch)
            if epoch % self.cfg.save_every == 0 or epoch == total:
                self.save_checkpoint(self.ckpt_path, epoch)
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump({"config": asdict(self.cfg), "class_names": self.class_names,
                           "history": self.history}, f, indent=2, ensure_ascii=False)

        self.log(f"# Training finished: best {self.cfg.monitor}={self.best:.4f} @ epoch {self.best_epoch}")
        return self.history

    # ---------------------------------------------------------- save / resume
    def save_checkpoint(self, path: Optional[str] = None, epoch: int = 0,
                        extra: Optional[Dict] = None) -> str:
        """Save a full checkpoint: model + optimizer + scheduler + scaler + RNG + history + best."""
        path = path or self.ckpt_path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ckpt = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict() if self.sched is not None else None,
            "scaler": self.scaler.state_dict(),
            "best": self.best,
            "best_epoch": self.best_epoch,
            "history": self.history,
            "class_names": self.class_names,
            "config": asdict(self.cfg),
            # * to 'join up' on resume, the random states must be saved too
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                # the DataLoader's own generator is also a source of randomness; if not saved, the
                # sample order changes every epoch on resume - the second hidden cause of
                # "loss curve won't join up"
                "loader": (self.train_loader.generator.get_state().cpu()
                           if getattr(self.train_loader, "generator", None) is not None else None),
            },
            "extra": extra or {},
        }
        torch.save(ckpt, path)
        return path

    def load_checkpoint(self, path: Optional[str] = None, strict: bool = True) -> int:
        """Restore a checkpoint, returning **the next epoch to train**.

        Restoring model weights alone is not enough: if any of optimizer momentum, scheduler progress,
        or AMP's loss scale is lost, the resume trajectory will differ from 'training in one go'.
        """
        path = path or self.ckpt_path
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"], strict=strict)
        if "optimizer" in ck and ck["optimizer"] is not None:
            self.opt.load_state_dict(ck["optimizer"])
        if self.sched is not None and ck.get("scheduler") is not None:
            self.sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler") is not None:
            self.scaler.load_state_dict(ck["scaler"])
        self.best = ck.get("best", self.best)
        self.best_epoch = ck.get("best_epoch", 0)
        self.history = ck.get("history", [])
        self.class_names = ck.get("class_names", self.class_names)
        rng = ck.get("rng")
        if rng is not None:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu() if torch.is_tensor(rng["torch"]) else rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
            gen = getattr(self.train_loader, "generator", None)
            if gen is not None and rng.get("loader") is not None:
                gen.set_state(rng["loader"].cpu())
        self.start_epoch = int(ck["epoch"]) + 1
        self.log(f"# Resumed from {path}: epoch={ck['epoch']} best={self.best:.4f} "
                 f"lr={self._step_lr():.2e}  next epoch={self.start_epoch}")
        return self.start_epoch

    # ---------------------------------------------------------- report
    def report(self, loader: Optional[DataLoader] = None, threshold: Optional[float] = None) -> Dict:
        """Produce a human-readable evaluation report on any loader (for the test set)."""
        loader = loader or self.val_loader
        y_true, y_pred, y_prob = self.predict(loader)
        m = evaluate_classifier(y_true, y_prob, self.class_names, threshold=threshold)
        self.log(f"\n{'=' * 70}\nEvaluation report  n={len(y_true)}  threshold={m['threshold']}")
        self.log(f"{'Class':<12}{'Support':>8}{'Precision':>10}{'Recall':>10}{'F1':>10}")
        for r in m["per_class"]:
            self.log(f"{r['cls']:<12}{r['support']:>8}{r['precision']:>10.4f}"
                     f"{r['recall']:>10.4f}{r['f1']:>10.4f}")
        cm = np.array(m["confusion"])
        self.log(f"Accuracy {m['acc']:.4f}   macro-F1 {m['macro_f1']:.4f}   "
                 f"weighted-F1 {m['weighted_f1']:.4f}")
        self.log("Confusion matrix (rows=true, cols=pred):")
        self.log(f"{'':<12}" + "".join(f"{c:>11}" for c in self.class_names))
        for i, c in enumerate(self.class_names):
            self.log(f"{c:<12}" + "".join(f"{v:>11d}" for v in cm[i]))
        return m
