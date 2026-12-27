"""2D dataset: directory classification -> Dataset / DataLoader.

Teaching focus (Stage 1, D2):
  - Splits must be done at the **sample level**, and the three sets must be mutually disjoint
  - Medical data splits must be by patient; the MedNIST data of D3-D5 is 'one image per slice' with no patient concept,
    but the discipline that 'the test set takes no part in any tuning' still applies
  - Class imbalance must be handled with a sampler or weighting, not by 'just running more epochs to balance it'
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


def list_classes(root: str) -> List[str]:
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def scan_dataset(root: str, extensions=(".png", ".jpg", ".jpeg")) -> Tuple[List[str], List[int], List[str]]:
    """Scan a directory-classification dataset; return (file list, labels, class names).

    MedNIST directory structure:
        root/AbdomenCT/000000.jpeg
        root/BreastMRI/000000.jpeg
        ...
    """
    classes = list_classes(root)
    c2i = {c: i for i, c in enumerate(classes)}
    files, labels = [], []
    for c in classes:
        fs = sorted(
            f
            for f in glob.glob(os.path.join(root, c, "*"))
            if f.lower().endswith(extensions)
        )
        files.extend(fs)
        labels.extend([c2i[c]] * len(fs))
    return files, labels, classes


def split_by_ratio(n: int, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Split by ratio and **shuffle before** slicing, to avoid systematic bias from sorting by filename.

    Medical imaging filenames often carry information (patient ID, date, scan order);
    splitting directly in order can make the training and test sets come from different patients -- this is the most insidious leakage.
    """
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    # ⚠️ Do NOT sort this result again!
    # The original indices are arranged contiguously by class (AbdomenCT 0~9999, BreastMRI 10000~...);
    # sorting after shuffling just undoes the shuffle, and the first N samples will all fall into a single class.
    return (
        idx[n_test + n_val:].tolist(),
        idx[n_test: n_test + n_val].tolist(),
        idx[:n_test].tolist(),
    )


class ImageFolderDataset(Dataset):
    """Directory-classification dataset.

    Args:
        root: data root directory, with one class per subdirectory
        transform: callable, input (PIL.Image) -> Tensor
        indices: indices obtained from split_by_ratio, deciding which portion of the data this Dataset uses
    """

    CLASSES: List[str] = []

    def __init__(self, root: str, transform=None, indices=None, grayscale: bool = True):
        self.root = root
        files, labels, classes = scan_dataset(root)
        self.files: List[str] = files
        self.labels: List[int] = labels
        self.CLASSES = classes
        self.transform = transform
        self.grayscale = grayscale
        if indices is not None:
            self.files = [files[i] for i in indices]
            self.labels = [labels[i] for i in indices]

    def __len__(self):
        return len(self.files)

    def class_counts(self) -> Dict[str, int]:
        return {c: self.labels.count(i) for i, c in enumerate(self.CLASSES)}

    def __getitem__(self, i):
        img = Image.open(self.files[i])
        img = img.convert("L" if self.grayscale else "RGB")
        x = self.transform(img) if self.transform else torch_tensor(img, self.grayscale)
        return x, self.labels[i]


def torch_tensor(img: Image.Image, grayscale: bool = True):
    """PIL -> Tensor, float32 with values in [0,1], shape (C,H,W)."""
    import torch

    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    arr = arr / 255.0
    if not grayscale:
        arr = arr[:, :, :3]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class WeightedRandomSampler:
    """Give each sample a sampling probability inversely proportional to its class frequency, achieving class balance.

    This is the content of Stage 1 D4: the first solution to class imbalance.
    The other one (weighted cross-entropy) is in losses/cls_loss.py.
    """

    def __init__(self, labels: List[int], num_samples: int | None = None, seed: int = 0):
        counts = np.bincount(np.asarray(labels))
        w = 1.0 / np.maximum(counts, 1)
        self.weights = w[np.asarray(labels)].astype(np.float64)
        self.num_samples = num_samples or len(labels)
        self.rng = np.random.RandomState(seed)

    def __call__(self):
        return self.rng.choice(len(self.weights), self.num_samples, replace=True, p=self.weights / self.weights.sum())
