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

input_dir = "data/processed/test/input"
output_dir = "results/images"

os.makedirs(output_dir, exist_ok=True)

for img_name in os.listdir(input_dir):
    img_path = os.path.join(input_dir, img_name)

    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        out = model(x)

    out_img = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    out_img = (out_img * 255).astype("uint8")

    Image.fromarray(out_img).save(os.path.join(output_dir, img_name))

print("Test inference complete")
