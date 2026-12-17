"""The two models compared in this project."""
import torch.nn as nn
from torchvision import models as tvm


def conv_block(c_in, c_out):
    """3x3 conv -> BatchNorm -> ReLU -> 2x2 max-pooling (halves resolution)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Compact CNN trained from scratch.

    128x128 input -> 4 blocks (32, 64, 128, 256 channels; 64->32->16->8 spatial)
    -> global average pooling -> dropout -> linear classifier.
    """

    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def resnet18(num_classes, pretrained=True):
    """torchvision ResNet18 (ImageNet weights) with a new final layer; all layers are fine-tuned."""
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tvm.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(name, num_classes, cfg):
    if name == "small_cnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        return resnet18(num_classes, cfg["models"]["resnet18"].get("pretrained", True))
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
