"""The network: a U-Net on RGB whose deepest features are re-weighted by the height image.

A U-Net shrinks the image step by step to understand it (encoder), then grows it back to full size to
give every pixel a class (decoder). Encoder and decoder come from segmentation_models_pytorch (MIT).
`DepthAttention` is written from Fig. 3 of Schuegraf et al. 2024, whose code was never released.
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from torch import nn

from roof3d.data.labels import CLASS_NAMES


def conv_relu_bn(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(outputs)
    )


class DepthAttention(nn.Module):
    """Use heights to decide which positions and which feature channels matter.

    Fig. 3 gives layers, channels and strides. Kernel sizes are not given; 3x3, and 1x1 for the
    channel branch, are our choice.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.features = nn.Sequential(  # (1, 512, 512) -> (128, 16, 16)
            conv_relu_bn(1, 64, stride=2),
            nn.MaxPool2d(4),
            conv_relu_bn(64, 128),
            nn.MaxPool2d(4),
            conv_relu_bn(128, 128),
        )
        self.spatial = nn.Sequential(nn.Conv2d(128, 1, 3, padding=1), nn.Sigmoid())
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(128, channels, 1), nn.Sigmoid())

    def forward(self, features: torch.Tensor, dsm: torch.Tensor) -> torch.Tensor:
        depth = self.features(dsm)
        return features * self.spatial(depth) * self.channel(depth)


class HeightDetail(nn.Module):
    """Give the decoder the shape of the roofs at full size. Not in the papers.

    DepthAttention sees heights only on a 32 times smaller grid, too coarse for a ridge or a step between
    two roofs. This branch looks at the slopes in x and y and at the height above the surroundings.
    Its results are added to the features the decoder already uses. They start at exactly zero, so a
    trained network keeps its predictions when the branch is added to it.
    """

    WIDTHS = (24, 32, 48, 64)  # channels at 1, 1/2, 1/4 and 1/8 of the image size

    def __init__(self, targets: list[int]):
        super().__init__()
        inputs = (3, *self.WIDTHS)
        self.stages = nn.ModuleList(
            nn.Sequential(conv_relu_bn(inputs[i], width, stride=1 if i == 0 else 2), conv_relu_bn(width, width))
            for i, width in enumerate(self.WIDTHS)
        )
        self.add = nn.ModuleList(nn.Conv2d(w, t, 1) for w, t in zip(self.WIDTHS, targets, strict=True))
        for layer in self.add:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def describe(height: torch.Tensor) -> torch.Tensor:
        """(B, 1, H, W) heights in units of 10 m -> (B, 3, H, W): slope in x, slope in y, local height."""
        height = height.float()
        padded = F.pad(height, (1, 1, 1, 1), mode="replicate")
        slope_x = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
        slope_y = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
        around = F.avg_pool2d(height, 65, stride=1, padding=32, count_include_pad=False)
        # 10 x: a 45 degree roof gives 0.6 (0.3 with zoom 2). Walls would be far larger, so limit them.
        return torch.cat([10 * slope_x, 10 * slope_y, height - around], 1).clamp(-3, 3)

    def forward(self, height: torch.Tensor) -> list[torch.Tensor]:
        x, results = self.describe(height), []
        for stage, add in zip(self.stages, self.add, strict=True):
            x = stage(x)
            results.append(add(x))
        return results


class RoofUnet(nn.Module):
    """(B, 5, H, W) image -> (B, 4, H, W) class scores. H and W must be multiples of 32.

    `extra` more channels follow the class scores, for the ideas in training/ideas.py.
    Without height_detail the fifth channel (height in units of 10 m) is not used and may be missing.
    """

    def __init__(
        self,
        encoder: str = "efficientnet-b3",
        use_dsm: bool = True,
        pretrained: bool = False,
        height_detail: bool = False,
        extra: int = 0,
    ):
        super().__init__()
        # The group's 2023 paper trains from scratch. ImageNet weights (learned from everyday photos) are
        # our own variant; they replace only the random start of the encoder.
        self.encoder = smp.encoders.get_encoder(encoder, weights="imagenet" if pretrained else None)
        # Colours arrive as -1..1. ImageNet weights expect (value - mean) / std of values from 0 to 1.
        mean, std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) if pretrained else ([0.5] * 3, [0.5] * 3)
        self.register_buffer("mean", torch.tensor(mean).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(3, 1, 1), persistent=False)
        channels = list(self.encoder.out_channels)
        # The paper's bottleneck has 1536 channels: EfficientNet's last layer, which the library
        # creates but does not apply. ResNets have no such layer.
        self.widen = getattr(self.encoder, "_conv_head", None)
        if self.widen is not None:
            channels[-1] = self.widen.out_channels
        self.attention = DepthAttention(channels[-1]) if use_dsm else None
        self.decoder = UnetDecoder(channels, decoder_channels=(256, 128, 64, 32, 16))
        self.head = nn.Conv2d(16, len(CLASS_NAMES), 3, padding=1)
        # Last, so that the numbering of the older weights in a saved optimiser stays the same.
        self.detail = HeightDetail([16, *channels[1:4]]) if height_detail else None
        # After everything else, so that the other weights start the same with and without it.
        self.extra = nn.Conv2d(16, extra, 3, padding=1) if extra else None

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        rgb = ((image[:, :3] + 1) / 2 - self.mean) / self.std  # changes nothing without pretrained weights
        features = list(self.encoder(rgb))
        if self.widen is not None:
            features[-1] = F.silu(self.encoder._bn1(self.widen(features[-1])))
        if self.attention is not None:
            features[-1] = self.attention(features[-1], image[:, 3:4])
        if self.detail is None:
            return self.outputs(self.decoder(features))
        full, *smaller = self.detail(image[:, 4:5])
        for level, extra in enumerate(smaller, start=1):
            features[level] = features[level] + extra
        return self.outputs(self.decoder(features) + full)

    def outputs(self, features: torch.Tensor) -> torch.Tensor:
        scores = self.head(features)
        return scores if self.extra is None else torch.cat([scores, self.extra(features)], 1)
