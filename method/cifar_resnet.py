import torch
from torch import nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CifarResNet(nn.Module):
    def __init__(self, num_classes=10, width=32, blocks=(2, 2, 2), feature_dim=128):
        super().__init__()
        self.in_planes = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        layers = []
        for stage_index, num_blocks in enumerate(blocks):
            planes = width * (2**stage_index)
            stride = 1 if stage_index == 0 else 2
            layers.append(self._make_layer(planes, num_blocks, stride=stride))
        self.layers = nn.ModuleList(layers)
        self.proj = nn.Linear(self.in_planes, feature_dim)
        self.fc = nn.Linear(feature_dim, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for item_stride in strides:
            layers.append(BasicBlock(self.in_planes, planes, item_stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def features(self, x):
        out = self.stem(x)
        for layer in self.layers:
            out = layer(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return F.relu(self.proj(out), inplace=True)

    def forward(self, x, return_features=False):
        feat = self.features(x)
        logits = self.fc(feat)
        if return_features:
            return logits, feat
        return logits
