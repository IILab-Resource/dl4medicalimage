"""2D networks: SmallCNN baseline + ResNet classifier.

All architectures are implemented from scratch without calling torchvision.models - the focus of this day is the training loop,
because using off-the-shelf models would obscure what the residual blocks actually contribute. Data augmentation, in contrast, uniformly goes through torchvision.transforms.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================ Classification

class BasicBlock(nn.Module):
    """Basic ResNet residual block (pre-activation version).

    out = x + F(conv2(BN(ReLU(conv1(BN(ReLU(x)))))))
    The shortcut is aligned with a 1x1 convolution when the channel count or spatial size does not match.
    """

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Conv2d(cin, cout, 1, stride=stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = x if self.short is None else self.short(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class ResNet2D(nn.Module):
    """2D ResNet classifier.

    Args:
        num_classes: number of classes (MedNIST = 6)
        base: channel multiplier per stage; 64 for the 18-layer model, 32 for 32/44 layers
    """

    def __init__(self, num_classes: int = 6, base: int = 64, layers=(2, 2, 2, 2), small_input: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(1, base, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base)
        self.relu = nn.ReLU(inplace=True)
        # Small 64x64 images do not need extra downsampling in the stem: the CIFAR version of ResNet uses only conv-BN-ReLU in the stem.
        # (The original implementation's stride=1 pooling neither changes the size nor helps, and adds a redundant 3x3 max computation - wasted compute.)
        # Only large images like ImageNet use stride=2 3x3 pooling.
        self.pool_stem = nn.Identity() if small_input else nn.MaxPool2d(3, stride=2, padding=1)

        blocks = []
        cin = base
        for i, n in enumerate(layers):
            cout = base * 2 ** i
            for j in range(n):
                # The first block of each stage handles downsampling (stride=2 when i>0); all other blocks use stride=1
                blocks.append(BasicBlock(cin, cout, 2 if (i > 0 and j == 0) else 1))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn2 = nn.BatchNorm2d(cin)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        out = self.pool_stem(self.relu(self.bn1(self.conv1(x))))
        out = self.blocks(out)
        out = F.relu(self.bn2(out))
        out = self.pool(out).flatten(1)
        return self.fc(out)


class SmallCNN(nn.Module):
    """The smallest usable 3-layer CNN - the first baseline of D3.

    Get the training loop working with this model first, then switch to ResNet; only then can you see clearly what the residual blocks contribute.
    """

    def __init__(self, num_classes: int = 6, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(width * 4, num_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))
