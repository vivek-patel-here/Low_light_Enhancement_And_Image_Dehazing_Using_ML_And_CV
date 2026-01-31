import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torchvision.transforms as T
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

gt_dir = "data/processed/test/gt"
pred_dir = "results/images"

psnr_total = 0
ssim_total = 0
count = 0

for img_name in os.listdir(pred_dir):
    pred_path = os.path.join(pred_dir, img_name)
    gt_path = os.path.join(gt_dir, img_name)

    if not os.path.exists(gt_path):
        continue

    pred = transform(Image.open(pred_path).convert("RGB"))
    gt = transform(Image.open(gt_path).convert("RGB"))

    psnr_val = psnr(pred, gt).item()
    ssim_val = ssim(
        pred.permute(1, 2, 0).numpy(),
        gt.permute(1, 2, 0).numpy(),
        channel_axis=2,
        data_range=1.0
    )

    psnr_total += psnr_val
    ssim_total += ssim_val
    count += 1

if count == 0:
    print("No matching GT images found.")
else:
    print("Images evaluated:", count)
    print("Average PSNR:", psnr_total / count)
    print("Average SSIM:", ssim_total / count)
