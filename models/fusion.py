import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, dehaze_out, illum_out):
        return self.alpha * dehaze_out + (1 - self.alpha) * illum_out
