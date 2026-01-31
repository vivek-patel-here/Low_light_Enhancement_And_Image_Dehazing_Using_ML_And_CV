import torch
import torch.nn as nn

from models.backbone import LightweightEncoder
from models.dehaze_head import DehazeHead
from models.illumination_head import IlluminationHead
from models.fusion import FeatureFusion


class NightEnhanceNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = LightweightEncoder()
        self.dehaze_head = DehazeHead(128)
        self.illum_head = IlluminationHead(128)
        self.fusion = FeatureFusion()

    def forward(self, x):
        features = self.encoder(x)
        dehaze = self.dehaze_head(features)
        illum = self.illum_head(features)
        out = self.fusion(dehaze, illum)
        return out
