"""Both models take the same input: (B,1,28,28) float in [0,1]."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin, cout, stride), nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class CustomCNN(nn.Module):
    """Residual CNN trained from scratch: 28x28 -> 14x14 -> 7x7 -> global average pool -> 10 classes."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn(1, 32),
            ResBlock(32, 32),
            ResBlock(32, 64, stride=2),
            ResBlock(64, 128, stride=2),
            ResBlock(128, 128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.net((x - 0.5) / 0.5)


class TransferResNet18(nn.Module):
    """ImageNet-pretrained ResNet18 with a new 10-class head; resizes to 96x96 RGB + ImageNet normalization inside."""

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_classes))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=96, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return self.backbone((x - self.mean) / self.std)


MODEL_FILES = {"custom": "custom_cnn.pt", "transfer": "transfer_resnet18.pt"}


def build_model(name, pretrained=True):
    return CustomCNN() if name == "custom" else TransferResNet18(pretrained=pretrained)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(name, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(name, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["meta"]


@torch.no_grad()
def predict_logits(model, x, batch=1024):
    model.eval()
    return torch.cat([model(x[i:i + batch]).float() for i in range(0, len(x), batch)])
