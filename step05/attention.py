"""六种卷积注意力模块,全部手写(不调用第三方实现)。

统一接口:

    Attention(channels, r=16)

输入输出都是 (B, C, H, W) 且形状不变 -- 注意力只做"重标定":
用一个 0~1 的权重图乘回特征,决定"哪里/哪个通道更重要"。

分类:
    通道注意力        SE、ECA
    空间注意力        (CBAM 的 spatial 分支、sSE)
    通道 + 空间       CBAM、scSE、Coordinate Attention
    无参数            SimAM
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


# ================================================================ 通道注意力

class SE(nn.Module):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018) -- 通道注意力的开山之作。

    公式:
        s = sigmoid(W2 · ReLU(W1 · GAP(x)))     W1: C -> C/r,  W2: C/r -> C
        y = x * s

    动机:GAP 把 HxW 压成一个数,用全局信息判断"哪个通道重要";
        不同通道像不同"特征探测器",SE 让重要的探测器说话更响。
    参数量:2C²/r(极省,如 C=64, r=16 只有 512)。
    代价:GAP 丢掉全部空间信息 -- 它只知道"有没有",不知道"在哪里"。
    """

    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        hidden = max(channels // r, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        s = self.fc(x.mean((2, 3)))
        return x * s[:, :, None, None]


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020) -- SE 的轻量替代。

    公式:
        s = sigmoid(Conv1d_k(GAP(x)))
    与 SE 的区别:用 1D 卷积代替两层 FC。
    为什么:SE 的降维(C -> C/r)会损伤通道信息;直接做 k 近邻的跨通道交互即可。
    k 自适应:k = |log2(C) + b| / γ 取最近的奇数(γ=2, b=1)。
    参数量:k(约 3),比 SE 的 2C²/r 小几个数量级。
    """

    def __init__(self, channels: int, r: int = 16, gamma: int = 2, b: int = 1):
        super().__init__()
        k = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 else k + 1
        self.k = max(k, 3)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.k, padding=self.k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = x.mean((2, 3))                                    # B, C
        y = self.conv(y.unsqueeze(-1).transpose(1, 2))         # B, 1, C
        return x * self.sigmoid(y).transpose(1, 2).unsqueeze(-1)


# ================================================================ 通道 + 空间

class ChannelAttention(nn.Module):
    """CBAM 的通道分支:max 和 avg 两个池化共享同一个 MLP,结果相加。

    为什么要 max:avg 代表"平均激活",max 代表"最显著激活";
    SE 只用了 avg,CBAM 认为两者互补。
    """

    def __init__(self, channels: int, r: int = 16, use_max: bool = True):
        super().__init__()
        hidden = max(channels // r, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        self.use_max = use_max

    def forward(self, x):
        y = self.mlp(x.mean((2, 3)))
        if self.use_max:
            y = y + self.mlp(x.amax((2, 3)))
        return x * self.sigmoid(y)[:, :, None, None]


class SpatialAttention(nn.Module):
    """CBAM 的空间分支:沿通道取 avg 和 max,拼成 2 个通道,再用 7x7 卷积出空间图。

    为什么是 7x7:要覆盖足够大的邻域,决定一个位置重不重要。
    """

    def __init__(self, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx = x.amax(1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018) -- 先通道,后空间。

    公式:
        x = x * s_c(通道注意力)
        y = x * s_s(空间注意力)
    动机:SE 只有通道;但"病灶在哪"同样重要。两者串联,各管一件事。
    参数量:2C²/r + 98(空间卷积 k=7)。
    use_max=False 可以去掉 max 池化(消融实验)。
    """

    def __init__(self, channels: int, r: int = 16, use_max: bool = True):
        super().__init__()
        self.ca = ChannelAttention(channels, r, use_max)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class SCSE(nn.Module):
    """scSE (Roy et al., 2018) -- 医学分割里最常见的注意力之一。

    公式:
        cSE(x) = x * sigmoid(FC(ReLU(FC(GAP(x)))))     通道重标定
        sSE(x) = x * sigmoid(Conv1x1(x))                空间重标定
        out    = cSE(x) + sSE(x)                        两者相加(不是串联)
    为什么相加:两路各自独立地强调重要的地方,相加后两种信息都保留。
    """

    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        hidden = max(channels // r, 1)
        self.cse = nn.Sequential(
            nn.Linear(channels, hidden, bias=False), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False), nn.Sigmoid(),
        )
        self.sse = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        c = x * self.cse(x.mean((2, 3)))[:, :, None, None]
        s = x * self.sse(x)
        return c + s


class CoordAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) -- 带上位置的通道注意力。

    公式:
        沿 W 池化 -> (B,C,H,1);沿 H 池化 -> (B,C,1,W);拼接
        -> Conv1x1 -> 拆成两个方向 -> 两个 sigmoid 图
        y = x * a_h * a_w
    动机:SE 的 GAP 把位置信息全部丢掉。这里沿两个方向分别池化,
        保留了"行/列在哪"的信息,再用一维注意力乘回去。
    为什么适合医学影像:病灶的位置往往就是判别依据。
    """

    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        hidden = max(channels // r, 8)
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(hidden, channels, 1)
        self.conv_w = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = x.mean(3, keepdim=True)                          # B,C,H,1
        x_w = x.mean(2, keepdim=True).permute(0, 1, 3, 2)       # B,C,W,1
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))   # B,C,H+W,1
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                          # B,C,1,W
        return x * torch.sigmoid(self.conv_h(y_h)) * torch.sigmoid(self.conv_w(y_w))


class SimAM(nn.Module):
    """SimAM (Yang et al., ICML 2021) -- 零参数注意力。

    公式(每个神经元一个能量):
        e = (x - μ)² / (4(σ² + λ)) + 0.5
        y = x * sigmoid(e)
    直觉:一个神经元和周围越"不一样"(能量越大),越重要。
        μ、σ² 都在每个样本的 HxW 上算,所以完全不需要参数。
    代价:没有可学习参数 = 也没法"学"出任务特定的偏好。
    """

    def __init__(self, channels: int = 0, r: int = 16, lam: float = 1e-4):
        super().__init__()
        self.lam = lam

    def forward(self, x):
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean((2, 3), keepdim=True)) ** 2
        v = d.sum((2, 3), keepdim=True) / max(n, 1)
        return x * torch.sigmoid(d / (4 * (v + self.lam)) + 0.5)


# ================================================================ 工厂

ATTENTIONS = {
    "se": SE,
    "eca": ECA,
    "cbam": CBAM,
    "scse": SCSE,
    "coord": CoordAttention,
    "simam": SimAM,
}


def make_attention(name: str | None, channels: int, r: int = 16, **kwargs) -> nn.Module:
    """按名字创建注意力模块;name 为 None/"none" 时返回恒等映射。

    kwargs 透传给具体模块(如 CBAM 的 use_max=False),
    这样换一种注意力/改一个开关都只改一个参数,保证对比实验是单变量。
    """
    if name is None or name == "none":
        return nn.Identity()
    return ATTENTIONS[name](channels, r, **kwargs)
