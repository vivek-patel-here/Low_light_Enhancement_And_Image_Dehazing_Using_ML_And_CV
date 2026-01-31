import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from models.backbone import LightweightEncoder

model = LightweightEncoder()
x = torch.randn(1, 3, 128, 128)

y = model(x)

print("Input shape :", x.shape)
print("Output shape:", y.shape)
