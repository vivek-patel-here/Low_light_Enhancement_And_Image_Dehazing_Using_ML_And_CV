import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class NightEnhanceDataset(Dataset):
    def __init__(self, input_dir, gt_dir, img_size=256):
        self.input_dir = input_dir
        self.gt_dir = gt_dir
        self.images = sorted(os.listdir(input_dir))

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        input_path = os.path.join(self.input_dir, self.images[idx])
        gt_path = os.path.join(self.gt_dir, self.images[idx])

        input_img = Image.open(input_path).convert("RGB")
        gt_img = Image.open(gt_path).convert("RGB")

        return self.transform(input_img), self.transform(gt_img)
