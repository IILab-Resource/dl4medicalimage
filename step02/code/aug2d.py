"""2D data augmentation -- consistently use torchvision.transforms, no hand-written operators.

This file does only three things:
  1. Assemble augmentation pipelines with torchvision (train_transform / val_transform);
  2. Fix the mean/std so that train / val / test use the same statistics;
  3. Write down "which augmentations are forbidden in medical imaging" in the comments --
     judgment is what this lesson actually teaches.

Conventions:
  - Input is PIL.Image (the dataset uniformly converts to "L"), output is a
    (1, H, W) float32 Tensor
  - The training set may be random; the validation/test sets must be fully deterministic

Medical no-go zones (copying the ImageNet config verbatim = mass-producing fake samples):
  - No horizontal/vertical flips: a MedNIST label is "which body part is this", and
    flipping destroys anatomical semantics; for segmentation, flipping is equally wrong
    for left-right asymmetric organs (brain, spleen, liver).
  - No large rotations: +/-15 degrees is the empirical upper limit; beyond that the
    "supine anatomical relationships" no longer hold.
  - No saturation/hue: with T.ToTensor(), medical grayscale images have only intensity,
    no "color".
  - The fill value for rotation/translation is 0 (-1000 HU on CT = air), so "air"
    appears out of nowhere at the borders; keep angles small and p low --
    this is the most typical source of fake samples from geometric augmentation on CT.
"""
from __future__ import annotations

from torchvision import transforms as T

# Keep the same statistics as image_folder / trainer2d
MEAN = (0.5,)
STD = (0.5,)

# Edge information is more "expensive" in medical images than in natural images;
# use bicubic interpolation uniformly
_INTERP = T.InterpolationMode.BICUBIC


def train_transform(size: int = 64) -> T.Compose:
    """Training-set augmentation pipeline.

    Ordering principle: **geometry first, intensity second**; geometric operators act
    on the PIL image, intensity operators act on the Tensor.
    Every step keeps a p value so individual steps can be disabled for ablation in class.
    """
    return T.Compose([
        # 0) Fallback: even if RGB comes in, force a single channel
        #    (the first layer of net2d has 1 channel)
        T.Grayscale(num_output_channels=1),

        # 1) Random crop + resize (replaces hand-written RandomCrop / padding-resize)
        #    Do not let the scale lower bound drop below 0.8, or lesions get cropped out
        T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05),
                            interpolation=_INTERP),

        # 2) Rotation / translation / slight scaling: simulate positioning error,
        #    not "spin the image for fun"
        T.RandomApply([
            T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.95, 1.05),
                           interpolation=_INTERP, fill=0),
        ], p=0.5),

        # 3) Mild blur: simulate resolution differences from reconstruction kernels / slice thickness
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),

        # 4) Convert to Tensor, values in [0,1]; all subsequent operators act on the Tensor
        T.ToTensor(),

        # 5) Intensity augmentation: brightness/contrast ~= different windowing.
        #    Deliberately no saturation/hue
        T.RandomApply([T.ColorJitter(brightness=0.15, contrast=0.2)], p=0.6),

        # 6) Normalization: the last step, must be exactly identical to val_transform
        T.Normalize(MEAN, STD),
    ])


def val_transform(size: int = 64) -> T.Compose:
    """Validation / test set: only deterministic Resize + CenterCrop + Normalize.

    * No random operator is allowed here. Once the validation set has randomness,
      early stopping, best-checkpoint selection, and every number in the report
      become invalid.
    """
    return T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize(size, interpolation=_INTERP),   # shrink the short side to size
        T.CenterCrop(size),                      # then crop to size x size
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
