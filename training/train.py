import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader
from models.network import NightEnhanceNet
from datasets.dataset_loader import NightEnhanceDataset
from losses.reconstruction import ReconstructionLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = NightEnhanceNet().to(device)
criterion = ReconstructionLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

dataset = NightEnhanceDataset(
    input_dir="data/processed/train/input",
    gt_dir="data/processed/train/gt"
)

loader = DataLoader(dataset, batch_size=4, shuffle=True)

for epoch in range(5):
    model.train()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "model.pth")
