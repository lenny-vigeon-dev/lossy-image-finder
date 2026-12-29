import torch.nn as nn
import torch
from . import AClassifierModel
from src.dataloaders import COMPRESSIONS
from math import prod

class Classifier4a(AClassifierModel):
    def __init__(self):
        super(Classifier4a, self).__init__(
            (64, 64),
            COMPRESSIONS,
            "Classifier V4a",
            "Classifier V4 with the 3x3 branch of Classifier V3w (128 256 256 256) instead of the 4x4 one",
            "MultiLabel"
        )

        def compute_downscale(resolution: tuple[int, int], factor: int):
            return (resolution[0] // factor, resolution[1] // factor)

        # Initial Feature Extraction
        out_layer: int = 128

        downscale_16: int = prod(compute_downscale(self.input_resolution, 16))


        self.conv_3x3_1 = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(downscale_16 * 256, out_layer),
        )

        self.fc1 = nn.Sequential(
            nn.PReLU(),
            nn.Linear(out_layer, len(self.classes)),
        )

    def forward(self, x: torch.Tensor):
        return self.fc1(self.conv_3x3_1(x))
