"""把注意力插进 ResNet -- day05-02 的模型骨架。

包含:

    ConvBNReLU      卷积 -> BN -> ReLU(本讲只用到这一块积木,直接内联,不再带整个 arch_zoo)
    AttnResBlock    带注意力的残差块(插入位置可配置)
    ResNetAttn      可插拔注意力的 ResNet
    MBConvSE        MBConv + SE(EfficientNet 原版的块)
    TinyMBConvNet   几个 MBConv 堆成的小网络(只用来做有/无 SE 的对照)
"""
from __future__ import annotations

import torch.nn as nn

from attention import SE, make_attention


class ConvBNReLU(nn.Sequential):
    """卷积 -> BN -> ReLU 三件套(3x3 卷积默认 padding=1 保持尺寸)。"""

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, p: int | None = None):
        p = k // 2 if p is None else p
        super().__init__(
            nn.Conv2d(cin, cout, k, s, p, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class AttnResBlock(nn.Module):
    """ResNet BasicBlock(post-activation)+ 注意力。

    两种插入位置:

        pos="inside"(标准位置,SE-ResNet 论文的做法):
            conv1-bn1-relu -> conv2-bn2 -> [注意力] -> + shortcut -> relu

        pos="after":
            conv1-bn1-relu -> conv2-bn2 -> + shortcut -> relu -> [注意力]

    为什么位置值得讨论:inside 是"重标定卷积特征";after 是"重标定整块输出",
    后者会连 shortcut 一起缩放。
    """

    def __init__(self, cin: int, cout: int, stride: int = 1,
                 attn: str = "se", pos: str = "inside", r: int = 16, attn_kwargs=None):
        super().__init__()
        kw = attn_kwargs or {}
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.short = (nn.Conv2d(cin, cout, 1, stride, bias=False)
                      if stride != 1 or cin != cout else None)
        self.attn = make_attention(attn, cout, r, **kw) if pos == "inside" else nn.Identity()
        self.attn_after = make_attention(attn, cout, r, **kw) if pos == "after" else nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.attn(self.bn2(self.conv2(out)))
        out = out + (x if self.short is None else self.short(x))
        out = self.relu(out)
        return self.attn_after(out)


class ResNetAttn(nn.Module):
    """注意力可插拔的 ResNet(CIFAR 风格 stem,4 个 stage,默认每 stage 2 个残差块)。

    Args:
        attn: none | se | eca | cbam | scse | coord | simam
        pos:  inside | after | stem
        r:    通道压缩比(SE 家族用)
    """

    def __init__(self, num_classes: int = 6, base: int = 32, layers=(2, 2, 2, 2),
                 attn: str = "se", pos: str = "inside", r: int = 16, attn_kwargs=None):
        super().__init__()
        self.stem = ConvBNReLU(1, base, 3)
        self.stem_attn = make_attention(attn, base, r, **(attn_kwargs or {})) if pos == "stem" else nn.Identity()
        block_attn = "none" if pos == "stem" else attn

        blocks, cin = [], base
        for i, n in enumerate(layers):
            cout = base * 2 ** i
            for j in range(n):
                blocks.append(AttnResBlock(cin, cout, 2 if (i > 0 and j == 0) else 1,
                                           block_attn, pos if pos != "stem" else "inside",
                                           r, attn_kwargs))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        out = self.stem_attn(self.stem(x))
        out = self.blocks(out)
        return self.fc(self.pool(out).flatten(1))


class MBConvSE(nn.Module):
    """MBConv + SE -- EfficientNet 原版的块。

    与不含 SE 的普通 MBConv 的唯一区别:
        depthwise 之后、1x1 降维之前,多一个 SE。

    结构: 1x1 升维 -> depthwise -> SE -> 1x1 降维 -> 残差
    use_se=False 即为普通 MBConv(对照用)。
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, expand: int = 6,
                 k: int = 3, r: int = 16, use_se: bool = True):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.expand = (nn.Sequential() if expand == 1 else nn.Sequential(
            nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU()))
        self.dw = nn.Sequential(
            nn.Conv2d(mid, mid, k, stride, k // 2, groups=mid, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU())
        self.se = SE(mid, r) if use_se else nn.Identity()
        self.project = nn.Sequential(nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.project(self.se(self.dw(self.expand(x))))
        return out + x if self.use_res else out


class TinyMBConvNet(nn.Module):
    """四个 MBConv 堆成的小网络,只用来做"有/无 SE"的对照实验。"""

    def __init__(self, num_classes: int = 6, use_se: bool = True, width: int = 32):
        super().__init__()
        self.stem = ConvBNReLU(1, width, 3, s=2)          # 64 -> 32
        self.blocks = nn.Sequential(
            MBConvSE(width, width * 2, 2, use_se=use_se),      # -> 16
            MBConvSE(width * 2, width * 2, 1, use_se=use_se),
            MBConvSE(width * 2, width * 4, 2, use_se=use_se),  # -> 8
            MBConvSE(width * 4, width * 4, 1, use_se=use_se),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(width * 4, num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.blocks(self.stem(x))).flatten(1))
