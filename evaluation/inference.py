import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from PIL import Image
import torchvision.transforms as T
from models.network import NightEnhanceNet

device = torch.device("cpu")

model = NightEnhanceNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

img = Image.open("data/processed/train/input/{}".format(
    os.listdir("data/processed/train/input")[0]
)).convert("RGB")

x = transform(img).unsqueeze(0)

with torch.no_grad():
    out = model(x)

out_img = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()

Image.fromarray((out_img * 255).astype("uint8")).save("results/images/sample_output.png")

print("Inference complete")
