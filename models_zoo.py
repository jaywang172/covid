"""Classic CNN backbones for single-channel chest X-ray classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm


def _first_conv_to_1ch(module: nn.Conv2d) -> nn.Conv2d:
    old_w = module.weight.data
    new = nn.Conv2d(
        1,
        old_w.shape[0],
        kernel_size=module.kernel_size,
        stride=module.stride,
        padding=module.padding,
        dilation=module.dilation,
        groups=module.groups,
        bias=module.bias is not None,
        padding_mode=module.padding_mode,
    )
    with torch.no_grad():
        new.weight.copy_(old_w.mean(dim=1, keepdim=True))
        if module.bias is not None:
            new.bias.copy_(module.bias)
    return new


def build_resnet(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    weights = None
    if pretrained:
        if name == "resnet18":
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1
            m = tvm.resnet18(weights=weights)
        elif name == "resnet34":
            weights = tvm.ResNet34_Weights.IMAGENET1K_V1
            m = tvm.resnet34(weights=weights)
        elif name == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2
            m = tvm.resnet50(weights=weights)
        else:
            raise ValueError(f"Unknown resnet variant: {name}")
    else:
        if name == "resnet18":
            m = tvm.resnet18(weights=None)
        elif name == "resnet34":
            m = tvm.resnet34(weights=None)
        elif name == "resnet50":
            m = tvm.resnet50(weights=None)
        else:
            raise ValueError(f"Unknown resnet variant: {name}")

    m.conv1 = _first_conv_to_1ch(m.conv1)
    in_f = m.fc.in_features
    m.fc = nn.Linear(in_f, num_classes)
    return m


def build_vgg16(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = tvm.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.vgg16_bn(weights=weights)
    m.features[0] = _first_conv_to_1ch(m.features[0])
    in_f = m.classifier[6].in_features
    m.classifier[6] = nn.Linear(in_f, num_classes)
    return m


def build_densenet121(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.densenet121(weights=weights)
    m.features.conv0 = _first_conv_to_1ch(m.features.conv0)
    in_f = m.classifier.in_features
    m.classifier = nn.Linear(in_f, num_classes)
    return m


class SmallCNN(nn.Module):
    """A shallow baseline CNN inspired by classic LeNet/AlexNet-style designs."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "small_cnn":
        return SmallCNN(num_classes=num_classes)
    if arch.startswith("resnet"):
        return build_resnet(arch, num_classes, pretrained=pretrained)
    if arch in ("vgg16", "vgg16_bn"):
        return build_vgg16(num_classes, pretrained=pretrained)
    if arch in ("densenet121",):
        return build_densenet121(num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported arch={arch!r}. Try: resnet18,resnet34,resnet50,vgg16,densenet121,small_cnn")
