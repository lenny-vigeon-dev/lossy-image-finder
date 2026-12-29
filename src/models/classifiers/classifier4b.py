import torch.nn as nn
import torch
from . import AClassifierModel
from src.dataloaders import COMPRESSIONS
from math import prod

class Classifier4b(AClassifierModel):
    def __init__(self):
        super(Classifier4b, self).__init__(
            (64, 64),
            COMPRESSIONS,
            "Classifier V4b",
            "Classifier V4 with the 4x4 and 3x3 branches of Classifier V3p: 64 128 128 128 in both",
            "MultiLabel"
        )

        def compute_downscale(resolution: tuple[int, int], factor: int):
            return (resolution[0] // factor, resolution[1] // factor)

        # Initial Feature Extraction
        out_layer: int = 128

        downscale_16: int = prod(compute_downscale(self.input_resolution, 16))


        self.conv_4x4_2 = nn.Sequential(
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(3, 64, kernel_size=4, stride=1, padding=0),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_16 * 128, out_layer),
        )
        self.conv_3x3_1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_16 * 128, out_layer),
        )

        self.fc1 = nn.Sequential(
            nn.PReLU(),
            nn.Linear(out_layer * 2, len(self.classes)),
        )

    def forward(self, x: torch.Tensor):
        return self.fc1(
            torch.cat([
                self.conv_4x4_2(x),
                self.conv_3x3_1(x),
            ], dim=1
        ))
