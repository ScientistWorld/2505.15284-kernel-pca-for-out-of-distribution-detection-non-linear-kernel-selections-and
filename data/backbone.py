"""Frozen CIFAR-10 ResNet-18 backbone used by every method in this gym.

The weights are the standard cross-entropy CIFAR-10 ResNet-18 released with
"Out-of-distribution Detection with Deep Nearest Neighbors" (Sun et al., 2022,
github.com/deeplearning-wisc/knn-ood, file CIFAR-10/resnet18/checkpoint_100.pth.tar).
That is the checkpoint the KPCA paper uses for its CIFAR-10 table (Appendix B.2).
The architecture below mirrors knn-ood ``models/resnet.py::ResNetCifar`` so the
released state dict loads strictly. Features are the 512-d penultimate
(global-average-pooled) activations; logits are ``fc(features)``.

Preprocessing follows knn-ood ``util/data_loader.py::transform_test``:
resize to 32x32 (bilinear), ToTensor, Normalize(CIFAR mean/std below).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CHECKPOINT = Path("data/downloads/knn_ood/CIFAR-10/resnet18/checkpoint_100.pth.tar")
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)
FEATURE_DIM = 512
NUM_CLASSES = 10


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        residual = self.downsample(x) if self.downsample is not None else x
        return F.relu(out + residual)


class ResNet18Cifar(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        feat = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return feat, self.fc(feat)


def load_backbone(path: str | Path = CHECKPOINT) -> ResNet18Cifar:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {key.replace("module.", ""): value for key, value in state.items()}
    model = ResNet18Cifar()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"checkpoint is missing keys: {missing}")
    if unexpected:
        print(f"[backbone] ignoring unexpected checkpoint keys: {unexpected}")
    model.eval()
    return model


def fc_parameters(model: ResNet18Cifar) -> tuple[np.ndarray, np.ndarray]:
    return (
        model.fc.weight.detach().cpu().numpy().astype(np.float32),
        model.fc.bias.detach().cpu().numpy().astype(np.float32),
    )


def preprocess(images_uint8_nhwc: np.ndarray) -> torch.Tensor:
    x = images_uint8_nhwc.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


@torch.no_grad()
def extract_features(model: ResNet18Cifar, images_uint8_nhwc: np.ndarray, batch_size: int = 500) -> np.ndarray:
    """Return float32 penultimate features (N, 512) for uint8 NHWC 32x32 images."""
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(images_uint8_nhwc), batch_size):
        batch = preprocess(images_uint8_nhwc[start : start + batch_size]).to(device)
        feat, _ = model(batch)
        out.append(feat.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def quantize(features: np.ndarray) -> np.ndarray:
    """All shipped feature sets are stored as float16; this is the single rounding step."""
    return features.astype(np.float16)


def logits_from_features(features_f16: np.ndarray, fc_weight: np.ndarray, fc_bias: np.ndarray) -> np.ndarray:
    """Logits are recomputed from the stored (float16-rounded) features so the two always agree."""
    return (features_f16.astype(np.float32) @ fc_weight.T + fc_bias).astype(np.float32)
