"""模型度量工具:参数量与计算量(乘加次数 MACs)。

为什么单独一个文件:
    "这个模型多大"有两个完全不同的答案 --
      参数量(params):占多少显存、模型文件多大
      计算量(MACs/FLOPs):跑一次要多少计算、决定速度
    两个数不一定同向变化:参数少不代表计算少,反之亦然,所以必须分开看。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """参数量。

    Args:
        trainable_only: True 时只数 requires_grad=True 的参数(冻结 backbone 时用)
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def count_flops(model: nn.Module, input_shape=(1, 1, 64, 64)) -> int:
    """统计 Conv2d / Linear 的乘加次数(MACs);FLOPs ≈ 2 × MACs。

    约定:
        卷积:  输出元素个数 × (kernel_h × kernel_w × in_channels / groups)
        全连接:输出元素个数 × in_features
    BN / 激活 / 池化的计算量占比很小,这里忽略(它们主要影响显存和访存)。

    Args:
        input_shape: (B, C, H, W)
    """
    macs = [0]
    handles = []

    def conv_hook(module: nn.Conv2d, inp, out):
        k = module.kernel_size[0] * module.kernel_size[1]
        macs[0] += out.numel() * k * (module.in_channels // module.groups)

    def linear_hook(module: nn.Linear, inp, out):
        macs[0] += out.numel() * module.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    param = next(model.parameters(), None)
    if param is not None:
        device = param.device
    else:
        buf = next(model.buffers(), None)
        device = buf.device if buf is not None else torch.device("cpu")
    model(torch.zeros(input_shape, device=device))
    model.train(was_training)
    for h in handles:
        h.remove()
    return macs[0]
