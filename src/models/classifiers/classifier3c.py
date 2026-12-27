import torch.nn as nn
import torch
from . import AClassifierModel, DEFAULT_CLASSES
from math import prod

class Classifier3c(AClassifierModel):
    def __init__(self):
        super(Classifier3c, self).__init__(
            (64, 64),
            DEFAULT_CLASSES,
            "Classifier V3c",
            "Classifier V3b without the 16x16 and 32x32 branches, and with twice the channels (64) in the 8x8 one"
        )

        def compute_downscale(resolution: tuple[int, int], factor: int):
            return (resolution[0] // factor, resolution[1] // factor)

        # Initial Feature Extraction
        out_layer: int = 128

        downscale_4: int = prod(compute_downscale(self.input_resolution, 4))


        self.conv_8x8_2 = nn.Sequential(
            nn.ZeroPad2d((3, 4, 3, 4)),
            nn.Conv2d(3, 64, kernel_size=8, stride=1, padding=0),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_4 * 64, out_layer),
        )
        self.conv_4x4_2 = nn.Sequential(
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(3, 32, kernel_size=4, stride=1, padding=0),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_4 * 32, out_layer),
        )
        self.conv_3x3_1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_4 * 64, out_layer),
        )
        self.conv_2x2_1 = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(3, 64, kernel_size=2, stride=1, padding=0),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_4 * 64, out_layer),
        )

        self.fc1 = nn.Sequential(
            nn.PReLU(),
            nn.Linear(out_layer * 4, len(self.classes)),
        )

    def forward(self, x: torch.Tensor):
        return self.fc1(
            torch.cat([
                self.conv_8x8_2(x),
                self.conv_4x4_2(x),
                self.conv_3x3_1(x),
                self.conv_2x2_1(x),
            ], dim=1
        ))
