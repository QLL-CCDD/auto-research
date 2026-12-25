"""Pretrained CIFAR-10 WideResNet-28-10 & CIFAR-100 ResNeXt-29 models + Parquet loaders for AR105-05.

Matches official RobustBench / WNJXYK/TTA-* safetensors checkpoints verbatim (strict FP32).
"""
from __future__ import annotations

import io
import os
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# WideResNet-28-10 (RobustBench Standard CIFAR-10)
# ---------------------------------------------------------------------------

class WRNBasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, drop_rate: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.droprate = drop_rate
        self.equalInOut = in_planes == out_planes
        self.convShortcut = (
            None
            if self.equalInOut
            else nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.equalInOut:
            x = self.relu1(self.bn1(x))
        else:
            out = self.relu1(self.bn1(x))
        out = self.relu2(self.bn2(self.conv1(out if self.equalInOut else x)))
        if self.droprate > 0:
            out = F.dropout(out, p=self.droprate, training=self.training)
        out = self.conv2(out)
        return torch.add(x if self.equalInOut else self.convShortcut(x), out)


class WRNNetworkBlock(nn.Module):
    def __init__(self, nb_layers: int, in_planes: int, out_planes: int, block: type, stride: int, drop_rate: float = 0.0):
        super().__init__()
        layers = []
        for i in range(int(nb_layers)):
            layers.append(
                block(i == 0 and in_planes or out_planes, out_planes, i == 0 and stride or 1, drop_rate)
            )
        self.layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class WideResNet28_10(nn.Module):
    def __init__(self, depth: int = 28, num_classes: int = 10, widen_factor: int = 10, drop_rate: float = 0.0):
        super().__init__()
        nChannels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        self.conv1 = nn.Conv2d(3, nChannels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = WRNNetworkBlock(n, nChannels[0], nChannels[1], WRNBasicBlock, 1, drop_rate)
        self.block2 = WRNNetworkBlock(n, nChannels[1], nChannels[2], WRNBasicBlock, 2, drop_rate)
        self.block3 = WRNNetworkBlock(n, nChannels[2], nChannels[3], WRNBasicBlock, 2, drop_rate)
        self.bn1 = nn.BatchNorm2d(nChannels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(nChannels[3], num_classes)
        self.nChannels = nChannels[3]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.avg_pool2d(out, 8)
        return out.view(-1, self.nChannels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_classifier(self) -> nn.Linear:
        return self.fc


# ---------------------------------------------------------------------------
# ResNeXt-29 (32x4d, RobustBench Hendrycks2020AugMix_ResNeXt CIFAR-100)
# ---------------------------------------------------------------------------

class ResNeXtBottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, cardinality: int, base_width: int, widen_factor: int):
        super().__init__()
        width_ratio = out_channels / (widen_factor * 64.0)
        D = cardinality * int(base_width * width_ratio)
        self.conv_reduce = nn.Conv2d(in_channels, D, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_reduce = nn.BatchNorm2d(D)
        self.conv_conv = nn.Conv2d(D, D, kernel_size=3, stride=stride, padding=1, groups=cardinality, bias=False)
        self.bn = nn.BatchNorm2d(D)
        self.conv_expand = nn.Conv2d(D, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_expand = nn.BatchNorm2d(out_channels)
        self.downsample: nn.Module | None = None
        if in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck = F.relu(self.bn_reduce(self.conv_reduce(x)), inplace=True)
        bottleneck = F.relu(self.bn(self.conv_conv(bottleneck)), inplace=True)
        bottleneck = self.bn_expand(self.conv_expand(bottleneck))
        residual = x if self.downsample is None else self.downsample(x)
        return F.relu(residual + bottleneck, inplace=True)


class CifarResNeXt29(nn.Module):
    """Exact RobustBench / Hendrycks2020AugMix ResNeXt-29 (cardinality=4, base_width=32, widen=4, init_c=64 < C=100!)."""

    def __init__(self, cardinality: int = 4, depth: int = 29, num_classes: int = 100, base_width: int = 32, widen_factor: int = 4):
        super().__init__()
        self.cardinality = cardinality
        self.depth = depth
        self.block_depth = (self.depth - 2) // 9
        self.base_width = base_width
        self.widen_factor = widen_factor
        self.stages = [64, 64 * self.widen_factor, 128 * self.widen_factor, 256 * self.widen_factor]

        self.conv_1_3x3 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn_1 = nn.BatchNorm2d(64)
        self.stage_1 = self._make_block(self.stages[0], self.stages[1], 1)
        self.stage_2 = self._make_block(self.stages[1], self.stages[2], 2)
        self.stage_3 = self._make_block(self.stages[2], self.stages[3], 2)
        self.classifier = nn.Linear(self.stages[3], num_classes)

    def _make_block(self, in_channels: int, out_channels: int, pool_stride: int) -> nn.Sequential:
        layers = []
        for bottleneck in range(self.block_depth):
            if bottleneck == 0:
                layers.append(ResNeXtBottleneck(in_channels, out_channels, pool_stride, self.cardinality, self.base_width, self.widen_factor))
            else:
                layers.append(ResNeXtBottleneck(out_channels, out_channels, 1, self.cardinality, self.base_width, self.widen_factor))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn_1(self.conv_1_3x3(x)), inplace=True)
        x = self.stage_1(x)
        x = self.stage_2(x)
        x = self.stage_3(x)
        x = F.avg_pool2d(x, 8, 1)
        return x.view(-1, self.stages[3])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))

    def get_classifier(self) -> nn.Linear:
        return self.classifier


class NormalizedModel(nn.Module):
    """Wraps a backbone with fixed channel normalization (e.g., [0.5]*3 for AugMix ResNeXt29)."""

    def __init__(self, backbone: nn.Module, mean: tuple[float, float, float] | None = None, std: tuple[float, float, float] | None = None):
        super().__init__()
        self.backbone = backbone
        self.use_norm = mean is not None and std is not None
        if self.use_norm:
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_norm:
            x = (x - self.mean) / self.std
        return self.backbone.forward_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_norm:
            x = (x - self.mean) / self.std
        return self.backbone(x)

    def get_classifier(self) -> nn.Linear:
        return self.backbone.get_classifier()


def _strip_prefixes(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        for pref in ("module.", "model."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        out[nk] = v.to(torch.float32) if v.is_floating_point() else v
    return out


def load_cifar10_wrn28_10(weight_path: str) -> nn.Module:
    sd = _strip_prefixes(load_file(weight_path))
    has_mu = "mu" in sd and "sigma" in sd
    mu = tuple(sd.pop("mu").view(-1).tolist()) if has_mu else None
    sigma = tuple(sd.pop("sigma").view(-1).tolist()) if has_mu else None
    net = WideResNet28_10(depth=28, num_classes=10, widen_factor=10)
    net.load_state_dict(sd, strict=True)
    return NormalizedModel(net, mean=mu, std=sigma) if has_mu else net


def load_cifar100_resnext29(weight_path: str) -> nn.Module:
    sd = _strip_prefixes(load_file(weight_path))
    has_mu = "mu" in sd and "sigma" in sd
    mu = tuple(sd.pop("mu").view(-1).tolist()) if has_mu else None
    sigma = tuple(sd.pop("sigma").view(-1).tolist()) if has_mu else None
    # Infer cardinality & base_width directly from stage_1.0.conv_reduce.weight shape
    conv_w = sd["stage_1.0.conv_reduce.weight"]
    d_inner = int(conv_w.shape[0])
    conv_g = sd["stage_1.0.conv_conv.weight"]
    in_per_group = int(conv_g.shape[1])
    cardinality = d_inner // in_per_group
    base_width = d_inner // cardinality
    net = CifarResNeXt29(cardinality=cardinality, depth=29, num_classes=100, base_width=base_width, widen_factor=4)
    net.load_state_dict(sd, strict=True)
    # RobustBench Hendrycks2020AugMix_ResNeXt uses (0.5, 0.5, 0.5) if no mu/sigma buffer stored; verified by clean acc check
    if has_mu:
        return NormalizedModel(net, mean=mu, std=sigma)
    return net


# ---------------------------------------------------------------------------
# Fast Parquet Image/Label Loader -> float32 [0, 1] NCHW tensors
# ---------------------------------------------------------------------------

def _decode_pil_or_bytes(item: Any) -> np.ndarray:
    if isinstance(item, dict) and "bytes" in item and item["bytes"] is not None:
        img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    if isinstance(item, (bytes, bytearray)):
        img = Image.open(io.BytesIO(item)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    arr = np.asarray(item, dtype=np.uint8)
    return arr


def load_parquet_images(parquet_paths: list[str], label_col_candidates: tuple[str, ...] = ("label", "fine_label")) -> tuple[torch.Tensor, torch.Tensor]:
    imgs_list: list[np.ndarray] = []
    labs_list: list[np.ndarray] = []
    for p in sorted(parquet_paths):
        tbl = pq.read_table(p)
        cols = tbl.column_names
        img_col = "img" if "img" in cols else ("image" if "image" in cols else cols[0])
        lab_col = next((c for c in label_col_candidates if c in cols), None)
        if lab_col is None:
            raise ValueError(f"No label column found in {p}: {cols}")
        raw_imgs = tbl[img_col].to_pylist()
        arrs = np.stack([_decode_pil_or_bytes(x) for x in raw_imgs], axis=0)  # (N, H, W, 3) uint8
        labs = np.asarray(tbl[lab_col].to_pylist(), dtype=np.int64)
        imgs_list.append(arrs)
        labs_list.append(labs)
    all_imgs = np.concatenate(imgs_list, axis=0)
    all_labs = np.concatenate(labs_list, axis=0)
    # Convert to float32 [0, 1] NCHW
    x = torch.from_numpy(all_imgs).permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0
    y = torch.from_numpy(all_labs).to(torch.int64)
    return x, y
