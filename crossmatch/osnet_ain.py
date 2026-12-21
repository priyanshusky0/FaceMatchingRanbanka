"""OSNet-AIN x1.0 (inference only), vendored from Torchreid.

Original: https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet_ain.py
Copyright (c) 2018 Kaiyang Zhou — MIT License. Zhou et al., "Learning Generalisable Omni-Scale Representations
for Person Re-Identification", TPAMI 2021. Changes: removed the training classifier head, pretrained-download code
and other widths; weights are loaded with torch.load(weights_only=True).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvLayer(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, padding: int = 0, IN: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, cin: int, cout: int, bn: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout) if bn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return self.bn(x) if self.bn is not None else x


class LightConv3x3(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class LightConvStream(nn.Module):
    def __init__(self, cin: int, cout: int, depth: int):
        super().__init__()
        self.layers = nn.Sequential(LightConv3x3(cin, cout), *[LightConv3x3(cout, cout) for _ in range(depth - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ChannelGate(nn.Module):
    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
        return x * g


class OSBlock(nn.Module):
    def __init__(self, cin: int, cout: int, reduction: int = 4, T: int = 4, IN_inside: bool = False):
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout, bn=not IN_inside)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
        self.IN = nn.InstanceNorm2d(cout, affine=True) if IN_inside else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        x2 = sum(self.gate(c(x1)) for c in self.conv2)
        x3 = self.conv3(x2)
        if self.IN is not None:
            x3 = self.IN(x3)
        identity = self.downsample(x) if self.downsample is not None else x
        return F.relu(x3 + identity)


def _block(kind: str, cin: int, cout: int) -> OSBlock:
    return OSBlock(cin, cout, IN_inside=(kind == "in"))


class OSNetAIN(nn.Module):
    """osnet_ain_x1_0 backbone + 512-d fc embedding."""

    def __init__(self) -> None:
        super().__init__()
        ch = [64, 256, 384, 512]
        kinds = [["in", "in"], ["bn", "in"], ["in", "bn"]]
        self.conv1 = ConvLayer(3, ch[0], 7, stride=2, padding=3, IN=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Sequential(_block(kinds[0][0], ch[0], ch[1]), _block(kinds[0][1], ch[1], ch[1]))
        self.pool2 = nn.Sequential(Conv1x1(ch[1], ch[1]), nn.AvgPool2d(2, stride=2))
        self.conv3 = nn.Sequential(_block(kinds[1][0], ch[1], ch[2]), _block(kinds[1][1], ch[2], ch[2]))
        self.pool3 = nn.Sequential(Conv1x1(ch[2], ch[2]), nn.AvgPool2d(2, stride=2))
        self.conv4 = nn.Sequential(_block(kinds[2][0], ch[2], ch[3]), _block(kinds[2][1], ch[3], ch[3]))
        self.conv5 = Conv1x1(ch[3], ch[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(ch[3], 512), nn.BatchNorm1d(512), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.conv5(self.conv4(x))
        v = self.global_avgpool(x).flatten(1)
        return self.fc(v)


def load_osnet_ain(path: str) -> OSNetAIN:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.removeprefix("module."): v for k, v in sd.items() if not k.removeprefix("module.").startswith("classifier.")}
    m = OSNetAIN()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"OSNet-AIN weights do not match the architecture: missing={missing[:5]} unexpected={unexpected[:5]}")
    m.eval()
    return m
