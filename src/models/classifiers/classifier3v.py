import torch.nn as nn
import torch
from . import AClassifierModel, DEFAULT_CLASSES
from math import prod

class Classifier3v(AClassifierModel):
    def __init__(self):
        super(Classifier3v, self).__init__(
            (64, 64),
            DEFAULT_CLASSES,
            "Classifier V3v",
            "A single 4x4 branch with twice the channels of Classifier V3p: 128 256 256 256"
        )

        def compute_downscale(resolution: tuple[int, int], factor: int):
            return (resolution[0] // factor, resolution[1] // factor)

        # Initial Feature Extraction
        out_layer: int = 128

        downscale_16: int = prod(compute_downscale(self.input_resolution, 16))


        self.conv_4x4_2 = nn.Sequential(
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(3, 128, kernel_size=4, stride=1, padding=0),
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
        return self.fc1(self.conv_4x4_2(x))
