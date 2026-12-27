import torch.nn as nn
import torch
from . import AClassifierModel, DEFAULT_CLASSES
from math import prod

class Classifier1(AClassifierModel):
    def __init__(self):
        super(Classifier1, self).__init__(
            (64, 64),
            DEFAULT_CLASSES,
            "Classifier V1",
            "Very lightweight architecture aimed to be fast"
        )

        def compute_downscale(resolution: tuple[int, int], factor: int):
            return (resolution[0] // factor, resolution[1] // factor)

        # Initial Feature Extraction
        out_chan: int = 128
        out_layer: int = 128

        out_chan_4: int = out_chan // 4
        out_chan_8: int = out_chan // 8
        downscale_4: int = prod(compute_downscale(self.input_resolution, 4))
        downscale_8: int = prod(compute_downscale(self.input_resolution, 8))


        self.conv_8x8_1 = nn.Sequential(
            nn.Conv2d(3, out_chan_4, kernel_size=8, stride=8, padding=0),
            nn.PReLU(),
            nn.Flatten(),
            nn.Linear(downscale_8 * out_chan_4, out_layer),
        )
        self.conv_8x8_2 = nn.Sequential(
            nn.ZeroPad2d((3, 4, 3, 4)),
            nn.Conv2d(3, out_chan_8, kernel_size=8, stride=1, padding=0),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=4, stride=4),
            nn.Flatten(),
            nn.Linear(downscale_4 * out_chan_8, out_layer),
        )
        self.conv_4x4_1 = nn.Sequential(
            nn.Conv2d(3, out_chan_4, kernel_size=4, stride=4, padding=0),
            nn.PReLU(),
            nn.Flatten(),
            nn.Linear(downscale_4 * out_chan_4, out_layer),
        )
        self.conv_4x4_2 = nn.Sequential(
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(3, out_chan_8, kernel_size=4, stride=1, padding=0),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=4, stride=4),
            nn.Flatten(),
            nn.Linear(downscale_4 * out_chan_8, out_layer),
        )
        self.conv_3x3_1 = nn.Sequential(
            nn.Conv2d(3, out_chan_4, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=4, stride=4),
            nn.Flatten(),
            nn.Linear(downscale_4 * out_chan_4, out_layer),
        )

        self.fc1 = nn.Sequential(
            nn.PReLU(),
            nn.Linear(out_layer * 5, len(self.classes)),
        )

    def forward(self, x: torch.Tensor):
        return self.fc1(
            torch.cat([
                self.conv_8x8_1(x),
                self.conv_8x8_2(x),
                self.conv_4x4_1(x),
                self.conv_4x4_2(x),
                self.conv_3x3_1(x),
            ], dim=1
        ))