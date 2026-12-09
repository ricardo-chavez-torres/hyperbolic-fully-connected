"""A Poincaré ResNet-18 for CIFAR, with the layout of the other ResNet-18s in the paper.

The Poincaré ResNet of van Spengler et al. (baselines/poincare_resnet, unmodified) has three
stages; its CIFAR default, hyperbolic-8-16-32-resnet-20, has 0.07M parameters, 160x fewer than
a ResNet-18 (11.2M). PoincareResNet18 builds the ResNet-18 of cifar_exp/main.py from the same Poincaré
layers instead: a 3x3 stem without max-pooling, four stages of two residual blocks with 64, 128,
256 and 512 channels and strides 1, 2, 2, 2, global average pooling and a Poincaré linear
classifier. Blocks, convolutions, batch norm, skip connections and curvature (0.1) are upstream's.

build_model(name, classes) returns it for name "hyperbolic-resnet-18" and passes every other name
to upstream's parse_model_from_name (e.g. "hyperbolic-8-16-32-resnet-20", or the ResNet-20 of about
the same size as the ResNet-18, "hyperbolic-104-208-416-resnet-20", 11.45M parameters).
checkpoint_blocks(model) trades speed for memory without changing the result.
"""
import sys
from pathlib import Path

import torch.nn as nn

UPSTREAM = Path(__file__).resolve().parent / "poincare_resnet"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
from models.nn import PoincareLinear  # noqa: E402
from models.resnets import parse_model_from_name  # noqa: E402
from models.resnets.hyperbolic import HyperbolicResNet  # noqa: E402

RESNET18 = "hyperbolic-resnet-18"


class PoincareResNet18(HyperbolicResNet):
    def __init__(self, classes, channel_dims=(64, 128, 256, 512), depths=(2, 2, 2, 2), **kwargs):
        # Upstream builds the stem, the first three stages and the balls; add the fourth stage
        # and a classifier on its width.
        super().__init__(classes=classes, channel_dims=list(channel_dims[:3]), depths=list(depths[:3]), **kwargs)
        self.channel_dims, self.depths = list(channel_dims), list(depths)
        self.group4 = self._make_group(in_channels=channel_dims[2], out_channels=channel_dims[3],
                                       depth=depths[3], stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = PoincareLinear(in_features=channel_dims[3], out_features=classes, ball=self.linear_ball)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.act_layer is not None:
            x = self.act(x)
        x = self.group1(x)
        x = self.group2(x)
        x = self.group3(x)
        x = self.group4(x)
        x = self.avg_pool(x)
        return self.fc(x.flatten(1))


def build_model(name, classes):
    if name == RESNET18:
        return PoincareResNet18(classes)
    return parse_model_from_name(name, classes)


def checkpoint_blocks(model):
    """Recompute each residual block's activations in the backward pass instead of storing them,
    so that wide models fit at batch 128 on 24 GB GPUs. The result is the same: the blocks have no
    randomness, and Poincaré batch norm always uses the current batch's statistics (its running
    statistics are never updated). Only speed and memory change."""
    from torch.utils.checkpoint import checkpoint
    from models.resnets.hyperbolic import ResidualBlock

    for block in model.modules():
        if isinstance(block, ResidualBlock):
            block.forward = (lambda fwd: lambda x: checkpoint(fwd, x, use_reentrant=False))(block.forward)
    return model
