"""九大 CNN 架构,从零实现(不调用 torchvision.models)。

时间线:
    1998 LeNet        第一个可端到端训练的 CNN
    2012 AlexNet      深度 + ReLU + Dropout + GPU
    2014 VGG          统一的 3x3 小核堆叠
    2014 GoogLeNet    多尺度并行分支 + 1x1 瓶颈
    2015 ResNet       残差连接
    2016 DenseNet     拼接式特征复用
    2017 MobileNet    深度可分离卷积
    2019 EfficientNet 复合缩放 + MBConv
    2022 ConvNeXt     把 Transformer 时代的设计搬回卷积

每个类都回答同样四个问题(见 docstring):
    当时要解决什么 -> 关键设计 -> 为什么这么设计 -> 代价是什么

全部适配 MedNIST:输入 (1, 64, 64),输出 num_classes 类。
统一的接口:`Model(num_classes=6, ...)`,返回 logits,可直接交给任意标准训练循环。
"""
from __future__ import annotations

from typing import Dict, Type

import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    """卷积 -> BN -> ReLU 三件套,2014 年之后的标配积木。

    3x3 卷积默认 padding=1(保持尺寸),stride 控制降采样。
    """

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, p: int | None = None, groups: int = 1):
        p = k // 2 if p is None else p
        super().__init__(
            nn.Conv2d(cin, cout, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


# ================================================================ 1998 LeNet

class LeNet(nn.Module):
    """LeNet-5 (LeCun et al., 1998) -- 第一个成功的 CNN。

    当时要解决什么:手写数字识别。之前是"人工设计特征 + 分类器"。
    关键设计:
        - 卷积 + 池化交替:卷积提局部特征,池化降低分辨率
        - 权重共享:同一个卷积核扫全图,参数量与图像大小无关
        - 端到端训练:所有层一起反向传播
    为什么这么设计:图像的"局部相关性 + 平移不变性"直接写进结构里。
    代价:太浅;全连接层参数多;Tanh 激活今天已被 ReLU 取代。
    本实现:输入适配 64x64(第一层 5x5 卷积加 padding=2 保持尺寸),两次池化;
        原版 S4 之后还有 C5 卷积(16x5x5 -> 120x1x1),本实现省略了 C5,
        直接展平 16x14x14 接 Linear(3136, 120);
        原版 S2/S4 是带可学习系数的下采样,这里简化为 AvgPool2d。
    """

    year, idea = 1998, "第一个可端到端训练的 CNN"

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.Tanh(), nn.AvgPool2d(2),    # 64 -> 32
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),              # 32 -> 14
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 120), nn.Tanh(),
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ================================================================ 2012 AlexNet

class AlexNet(nn.Module):
    """AlexNet (Krizhevsky et al., 2012) -- 深度学习爆发的起点。

    当时要解决什么:ImageNet 上传统方法到了瓶颈,网络能不能更深?
    关键设计:
        - 5 层卷积 + 3 层全连接,比 LeNet 深得多
        - ReLU 代替 Tanh:梯度不饱和,训练快数倍
        - Dropout(0.5):全连接层太重,靠随机失活抑制过拟合
        - 数据扩增 + 双 GPU 训练
    为什么这么设计:深度带来表达力,ReLU/Dropout/数据扩增是让它"训得动、不过拟合"的必要配套。
    代价:参数量巨大(原版 60M,主要在 FC);11x11 大核今天已不推荐。
    本实现:单通道;stem 用 stride=4 适配 64x64;卷积通道为 64/192/384/256/256,
        FC 缩小为 1024-256-num_classes;省略原版的 LRN,也**没有**加 BatchNorm
        (现代实现通常用 BN 替代 LRN;这里保持接近原版,不加 BN)。
    """

    year, idea = 2012, "深度 + ReLU + Dropout + GPU"

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 11, stride=4, padding=2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),   # 64 -> 15 -> 7
            nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),            # 7 -> 3
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),           # 3 -> 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(256, 1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(1024, 256), nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ================================================================ 2014 VGG

def _vgg_block(cin: int, cout: int, n: int) -> nn.Sequential:
    """n 层 3x3 卷积堆叠 + 一次池化(VGG 的基本单元)。"""
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        cin = cout
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class VGG(nn.Module):
    """VGG (Simonyan & Zisserman, 2014) -- 深度本身就是正则。

    当时要解决什么:AlexNet 的大卷积核(11x11、5x5)到底有没有必要?
    关键设计:
        - 只用 3x3 卷积 + 2x2 池化,重复堆叠
        - 每个 stage 通道翻倍,分辨率减半
    为什么这么设计:
        两层 3x3 的感受野等于一层 5x5,但参数 2*9=18 < 25,而且多了一次非线性;
        三层 3x3 = 一层 7x7(27 < 49)。小核 + 更深 = 更省参数、更强表达。
    代价:参数量极大(尤其 FC 层),计算昂贵。
    本实现:单通道;通道 32->64->128->256->512(原版为 64->128->256->512->512),
        每个卷积后带 BatchNorm(即 VGG-BN 变体;原版 2014 VGG 没有 BN);
        5 个 stage 共 8 层卷积(VGG-11 拓扑);结尾用 AdaptiveAvgPool2d(2) + Flatten
        接 512 维隐藏层,分类头只保留 1 个隐藏 FC
        (原版无 GAP,是 4096-4096-1000 三层 FC)。
    """

    year, idea = 2014, "统一的 3x3 小核堆叠:用深度换感受野"

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            _vgg_block(1, 32, 1),      # 64 -> 32
            _vgg_block(32, 64, 1),     # -> 16
            _vgg_block(64, 128, 2),    # -> 8
            _vgg_block(128, 256, 2),   # -> 4
            _vgg_block(256, 512, 2),   # -> 2
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
            nn.Linear(512 * 2 * 2, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ================================================================ 2014 GoogLeNet

class InceptionBlock(nn.Module):
    """Inception 模块(GoogLeNet):四个分支并行,输出在通道维拼接。

    分支: 1x1 | 1x1 -> 3x3 | 1x1 -> 5x5 | 3x3 maxpool -> 1x1
    为什么:
        - 同一层同时看到 1x1 / 3x3 / 5x5 多种尺度,不用人肉选"到底用几乘几"
        - 1x1 瓶颈先把通道压下来(如 192 -> 16 再做 5x5),否则计算量爆炸
        - 拼接而不是相加:不同尺度的特征保持独立
    bottleneck=False 可以关掉 1x1 瓶颈(消融实验用),体会计算量的差别。
    """

    def __init__(self, cin, c1, c3r, c3, c5r, c5, pool_proj, bottleneck: bool = True):
        super().__init__()
        self.b1 = ConvBNReLU(cin, c1, 1)
        if bottleneck:
            self.b2 = nn.Sequential(ConvBNReLU(cin, c3r, 1), ConvBNReLU(c3r, c3, 3))
            self.b3 = nn.Sequential(ConvBNReLU(cin, c5r, 1), ConvBNReLU(c5r, c5, 5))
        else:
            self.b2 = ConvBNReLU(cin, c3, 3)
            self.b3 = ConvBNReLU(cin, c5, 5)
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), ConvBNReLU(cin, pool_proj, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class GoogLeNet(nn.Module):
    """GoogLeNet / Inception v1 (Szegedy et al., 2014)。

    当时要解决什么:想加深加宽,但参数量和计算量受不了。
    关键设计:
        - Inception 模块:多尺度并行 + 1x1 瓶颈
        - 全局平均池化代替大 FC(参数量大降)
        - 辅助分类器(auxiliary classifier):给深层直接加监督信号
    为什么这么设计:1x1 瓶颈把 5x5 的计算量砍掉一个量级;
        GAP 把分类头的参数从百万级降到千级。
    代价:结构复杂,模块多,不好改。
    本实现:小型适配版本 —— stem 加了 BatchNorm、通道缩小(32->64->96);
        只保留 4 个 Inception 模块(原版有 9 个:3a/3b、4a-4e、5a/5b);
        省略 2 个辅助分类器,也省略原版的 LRN;分类头用 GAP + Dropout + Linear。
    """

    year, idea = 2014, "多尺度并行分支 + 1x1 瓶颈 + 全局平均池化"

    def __init__(self, num_classes: int = 6, bottleneck: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(1, 32, 7, s=2, p=3),   # 64 -> 32
            nn.MaxPool2d(3, 2, 1),            # -> 16
            ConvBNReLU(32, 64, 1),
            ConvBNReLU(64, 96, 3),
            nn.MaxPool2d(3, 2, 1),            # -> 8
        )

        def ib(*a):
            return InceptionBlock(*a, bottleneck=bottleneck)

        self.features = nn.Sequential(
            ib(96, 64, 96, 128, 16, 32, 32),      # -> 256
            ib(256, 128, 128, 192, 32, 96, 64),    # -> 480
            nn.MaxPool2d(3, 2, 1),                # -> 4
            ib(480, 192, 96, 208, 16, 48, 64),     # -> 512
            ib(512, 160, 112, 224, 24, 64, 64),    # -> 512
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


# ================================================================ 2015 ResNet

class ResBlock(nn.Module):
    """ResNet 的 BasicBlock(post-activation 顺序:conv-BN-ReLU -> conv-BN -> 加 shortcut -> ReLU)。

    每一块只学残差 F(x),恒等映射走捷径,深层网络至少不会比浅层差。

    use_shortcut=False 可以关掉捷径(消融实验用),复现"退化问题"。
    注意:self.short 的 1x1 投影卷积在 __init__ 中仍然会被创建,只是 forward 不使用;
    因此参数量与带 shortcut 的版本相同(这些投影是死参数)。
    如需"参数对齐"的对照,应在 use_shortcut=False 时不创建 self.short。
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, use_shortcut: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.short = (nn.Conv2d(cin, cout, 1, stride, bias=False)
                      if stride != 1 or cin != cout else None)
        self.use_shortcut = use_shortcut

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_shortcut:
            out = out + (x if self.short is None else self.short(x))
        return self.relu(out)


class ResNet(nn.Module):
    """ResNet (He et al., 2015) -- 深度学习的第二个转折点。

    当时要解决什么:网络越深,训练误差反而越大(退化问题,degradation),
        这不是过拟合,而是"深网络连恒等映射都学不好"。
    关键设计:残差连接 out = F(x) + x。
    为什么这么设计:
        如果某一层不需要变化,F 只需要学成 0,恒等映射天然可达;
        梯度也能沿捷径直接回传,缓解梯度消失。
    代价:计算量并没有下降;深网络显存占用大。
    本实现:CIFAR 风格 stem(3x3 stride=1,不加 7x7+maxpool),base 可调;
        4 个 stage 默认各 2 个 post-activation BasicBlock(层数、通道可配)。
    """

    year, idea = 2015, "残差连接:让深层网络至少不比浅层差"

    def __init__(self, num_classes: int = 6, base: int = 32, layers=(2, 2, 2, 2),
                 use_shortcut: bool = True):
        super().__init__()
        self.stem = ConvBNReLU(1, base, 3)          # 64x64 保持分辨率
        blocks, cin = [], base
        for i, n in enumerate(layers):
            cout = base * 2 ** i
            for j in range(n):
                blocks.append(ResBlock(cin, cout, 2 if (i > 0 and j == 0) else 1, use_shortcut))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.blocks(self.stem(x))).flatten(1))


# ================================================================ 2016 DenseNet

class DenseLayer(nn.Module):
    """DenseNet 的一层:BN-ReLU-1x1(4k) -> BN-ReLU-3x3(k),输出与输入拼接。

    1x1 瓶颈(4k)控制计算量,3x3 生成 k 个新通道(k = growth rate)。
    """

    def __init__(self, cin: int, growth: int = 12):
        super().__init__()
        self.conv = nn.Sequential(
            nn.BatchNorm2d(cin), nn.ReLU(inplace=True), nn.Conv2d(cin, 4 * growth, 1, bias=False),
            nn.BatchNorm2d(4 * growth), nn.ReLU(inplace=True),
            nn.Conv2d(4 * growth, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat([x, self.conv(x)], dim=1)


class DenseBlock(nn.Module):
    """n 个 DenseLayer 串联;每一层的输入是之前所有层的输出拼接。"""

    def __init__(self, cin: int, n: int, growth: int = 12):
        super().__init__()
        self.layers = nn.ModuleList([DenseLayer(cin + i * growth, growth) for i in range(n)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Transition(nn.Module):
    """两个 DenseBlock 之间:BN-ReLU -> 1x1 卷积压缩通道 -> 2x2 平均池化。

    本实现固定压到 24 通道:DenseNet 默认 growth=12 时由 48 -> 24(恰好减半);
    growth=4 时是 32 -> 24,并非始终按 0.5 的压缩率计算。
    """

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.AvgPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class DenseNet(nn.Module):
    """DenseNet (Huang et al., 2016) -- 特征复用做到极致。

    当时要解决什么:ResNet 是相加,信息在被覆盖;能不能让每一层都看到前面所有层?
    关键设计:concat 而不是 add;growth rate k 控制每层新增通道数;
        1x1 瓶颈 + transition 压缩控制参数量。
    为什么这么设计:
        - 特征复用:后面的层直接拿到前面的浅层特征(隐式的多尺度)
        - 更少的参数达到同等精度(k 很小,如 12)
        - 梯度可以从任意层直接流向前面的层(隐式深监督)
    代价:拼接导致显存占用高(每层都保存全部特征图);实现比 ResNet 稍麻烦。
    本实现:单通道,3 个 DenseBlock,growth rate 可调(消融:4 vs 12)。
    """

    year, idea = 2016, "拼接式特征复用:更少参数、更强的梯度流"

    def __init__(self, num_classes: int = 6, growth: int = 12):
        super().__init__()
        self.stem = ConvBNReLU(1, 24, 3)                       # 64
        self.features = nn.Sequential(
            DenseBlock(24, 2, growth), Transition(24 + 2 * growth, 24),   # -> 32
            DenseBlock(24, 2, growth), Transition(24 + 2 * growth, 24),   # -> 16
            DenseBlock(24, 2, growth),                                     # 48
            nn.BatchNorm2d(24 + 2 * growth), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(24 + 2 * growth, num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(self.stem(x))).flatten(1))


# ================================================================ 2017 MobileNet

class DepthwiseSeparable(nn.Module):
    """深度可分离卷积 = depthwise 3x3(逐通道)+ pointwise 1x1(通道混合)。

    计算量对比(cin -> cout,k=3):
        普通卷积:   H*W*cin*cout*9
        深度可分离: H*W*cin*9  +  H*W*cin*cout
    比值约 1/cout + 1/9:cout 很大时,计算量约是普通卷积的 1/8 ~ 1/9。

    depthwise=False 时 groups=1,退化为普通卷积(消融实验用)。
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, depthwise: bool = True):
        super().__init__()
        g = cin if depthwise else 1
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=g, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn2(self.pw(self.relu(self.bn1(self.dw(x))))))


class MobileNet(nn.Module):
    """MobileNet (Howard et al., 2017) -- 面向手机和嵌入式设备。

    当时要解决什么:ResNet 精度高但在移动端跑不动,参数和计算都太大。
    关键设计:用深度可分离卷积替换全部普通 3x3 卷积。
    为什么这么设计:把标准卷积拆成"逐通道的空间卷积 + 1x1 的通道混合",
        在几乎不损失表达力的情况下,计算量降约 8-9 倍。
    代价:精度略降;depthwise 卷积在 GPU 上访存效率一般(理论省 8 倍,实测常只有 2-3 倍)。
    本实现:width 固定;只保留 7 个 depthwise-separable 层、末层 512 通道
        (原版 v1 有 13 个、末层 1024);stem 用普通 3x3 卷积(与原版一致);
        激活统一用 ReLU(原版用 ReLU6);depthwise=False 可做消融。
    """

    year, idea = 2017, "深度可分离卷积:参数与计算量的性价比革命"

    def __init__(self, num_classes: int = 6, depthwise: bool = True):
        super().__init__()
        ds = lambda a, b, s=1: DepthwiseSeparable(a, b, s, depthwise)  # noqa: E731
        self.features = nn.Sequential(
            ConvBNReLU(1, 32, 3, s=2),        # 64 -> 32
            ds(32, 64),                      # -> 32
            ds(64, 128, 2),                  # -> 16
            ds(128, 128),
            ds(128, 256, 2),                 # -> 8
            ds(256, 256),
            ds(256, 512, 2),                 # -> 4
            ds(512, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


# ================================================================ 2019 EfficientNet

class MBConv(nn.Module):
    """MBConv(逆残差块;MobileNetV2 提出,EfficientNet 采用并加上 SE 与缩放)。

    结构: 1x1 升维(t 倍) -> depthwise kxk -> [SE:本实现省略] -> 1x1 降维 -> 残差
    (激活:升维与 depthwise 后接 BN+SiLU,projection 后只有 BN 不加激活;
     本实现同时省略了原版的 SE 与 DropPath)

    为什么叫"逆"残差:
        普通残差(ResNet)是 宽 -> 窄 -> 宽(瓶颈),
        逆残差是 窄 -> 宽 -> 窄:depthwise 卷积参数极少,
        先把通道升上去、在"高维空间"里做空间卷积,表达力更强。
    只有 stride=1 且输入输出通道相同时才加残差(形状要对得上)。
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, expand: int = 6, k: int = 3):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        layers = []
        if expand != 1:
            layers += [nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU()]
        layers += [
            nn.Conv2d(mid, mid, k, stride, k // 2, groups=mid, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU(),
            nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return out + x if self.use_res else out


_EFF_STAGES = [
    # (expand, out_channels, repeats, stride, kernel)
    (1, 16, 1, 1, 3),
    (6, 24, 2, 2, 3),
    (6, 40, 2, 2, 5),
    (6, 80, 3, 2, 3),
    (6, 112, 3, 1, 5),
    (6, 192, 4, 2, 5),
    (6, 320, 1, 1, 3),
]


class EfficientNet(nn.Module):
    """EfficientNet (Tan & Le, 2019) -- 该加多深、多宽、多大分辨率?

    当时要解决什么:深度、宽度、输入分辨率都能提升精度,但预算有限,怎么分配?
    关键设计:复合缩放(compound scaling):
        depth = α^φ,  width = β^φ,  resolution = γ^φ,  且 α·β²·γ² ≈ 2
        即:算力增加 2 倍时,三者按固定比例一起加,而不是只加一个。
    为什么这么设计:作者实验发现,只加深/只加宽/只加分辨率都会很快饱和,
        三者平衡时同样的算力换来更高精度。
    代价:搜索出来的结构难复现;depthwise 卷积在真实硬件上不一定快。
    本实现:stem 为 3x3 stride=2(1->32);7 个 stage 的配置与 EfficientNet-B0 相同:
        (t=1, c=16, n=1, s=1, k=3), (6,24,2,2,3), (6,40,2,2,5), (6,80,3,2,3),
        (6,112,3,1,5), (6,192,4,2,5), (6,320,1,1,3);
        depth_mult 缩放每个 stage 的重复数,width_mult 缩放通道数(通道取 8 的倍数);
        省略原版 MBConv 中的 SE 与 DropPath;
        上面 α·β^φ 的复合缩放只是背景说明,本类只暴露 depth_mult / width_mult 两个旋钮,
        输入分辨率不在类内缩放(通过改变输入张量尺寸实现)。
    """

    year, idea = 2019, "复合缩放:深度、宽度、分辨率一起加才划算"

    def __init__(self, num_classes: int = 6, depth_mult: float = 1.0, width_mult: float = 1.0):
        super().__init__()
        self.stem = ConvBNReLU(1, 32, 3, s=2)          # 64 -> 32
        blocks, cin = [], 32
        for t, c, n, s, k in _EFF_STAGES:
            cout = max(8, int(round(c * width_mult / 8)) * 8)
            rep = max(1, int(round(n * depth_mult)))
            for i in range(rep):
                blocks.append(MBConv(cin, cout, s if i == 0 else 1, t, k))
                cin = cout
        self.features = nn.Sequential(*blocks)
        head = max(64, int(round(1280 * width_mult / 8)) * 8)
        self.head = nn.Sequential(
            ConvBNReLU(cin, head, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(head, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


# ================================================================ 2022 ConvNeXt

class LayerNorm2d(nn.Module):
    """对通道维做 LayerNorm(保持 H,W)。

    PyTorch 的 LayerNorm 作用在最后一维,所以先转成 channels_last 再转回来。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """ConvNeXt Block (Liu et al., 2022):把 Transformer 时代的设计搬回卷积。

        7x7 depthwise -> LayerNorm -> 1x1 升 4 倍 -> GELU -> 1x1 降回 -> 层缩放残差

    与 ResNet block 的区别:
        1) 大卷积核 7x7(感受野更大,像自注意力的大窗口)
        2) 空间卷积只做 depthwise,通道混合交给 1x1
        3) LayerNorm 而不是 BatchNorm(不依赖 batch 统计)
        4) GELU 而不是 ReLU;5) 逆瓶颈(升 4 倍)
    use_gelu / use_ln=False 可做消融(换回 ReLU / BN)。
    """

    def __init__(self, dim: int, mlp_ratio: int = 4, layer_scale: float = 1e-6,
                 use_gelu: bool = True, use_ln: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim) if use_ln else nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * mlp_ratio, 1)
        self.act = nn.GELU() if use_gelu else nn.ReLU(inplace=True)
        self.pw2 = nn.Conv2d(dim * mlp_ratio, dim, 1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(1, dim, 1, 1))

    def forward(self, x):
        h = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return x + self.gamma * h


class ConvNeXt(nn.Module):
    """ConvNeXt (Liu et al., 2022) -- 卷积网络的反击。

    当时要解决什么:2022 年 ViT/Swin Transformer 在 ImageNet 上超过了 ResNet,
        "到底是 Transformer 更好,还是它用的训练技巧更好?"
    关键设计:把现代设计全部搬进 ResNet:
        patchify stem(4x4 stride 4,像 ViT 的 patch embedding)、
        7x7 depthwise 大核、逆瓶颈、LayerNorm、GELU、层缩放。
    为什么这么设计:作者做了一系列消融,发现把这些"现代化"逐步加上去,
        纯卷积网络也能达到 Swin Transformer 的精度 -- 架构没那么玄,设计细节才是关键。
    代价:训练技巧多、调参敏感;depthwise 大核在有些硬件上不友好。
    本实现:小型 [32,64,128,256] 四 stage、depths=(1,1,2,1),不是官方 T/S/B/L 配置;
        stem 为 4x4 stride=4 + LayerNorm,stage 间为 LayerNorm + 2x2 stride=2 卷积;
        use_gelu/use_ln 可做消融;省略官方训练配方中的 DropPath(stochastic depth)等技巧。
    """

    year, idea = 2022, "把 Transformer 的现代设计搬回卷积"

    def __init__(self, num_classes: int = 6, dims=(32, 64, 128, 256), depths=(1, 1, 2, 1),
                 use_gelu: bool = True, use_ln: bool = True):
        super().__init__()

        def norm(c):
            return LayerNorm2d(c) if use_ln else nn.BatchNorm2d(c)

        self.stem = nn.Sequential(nn.Conv2d(1, dims[0], 4, stride=4), norm(dims[0]))   # 64 -> 16
        stages = []
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            if i > 0:
                stages += [norm(dims[i - 1]), nn.Conv2d(dims[i - 1], dim, 2, stride=2)]
            stages += [ConvNeXtBlock(dim, use_gelu=use_gelu, use_ln=use_ln) for _ in range(depth)]
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(norm(dims[-1]), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(dims[-1], num_classes))

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


# ================================================================ 注册表

ARCHS: Dict[str, Type[nn.Module]] = {
    "LeNet": LeNet,
    "AlexNet": AlexNet,
    "VGG": VGG,
    "GoogLeNet": GoogLeNet,
    "ResNet": ResNet,
    "DenseNet": DenseNet,
    "MobileNet": MobileNet,
    "EfficientNet": EfficientNet,
    "ConvNeXt": ConvNeXt,
}
