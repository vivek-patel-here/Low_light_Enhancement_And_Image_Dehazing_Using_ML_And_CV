import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import torch
import torchvision.transforms as T
from PIL import Image
from models.network import NightEnhanceNet

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load model
model = NightEnhanceNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# transform
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

# open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # BGR -> RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # to tensor
    img = Image.fromarray(rgb)
    x = transform(img).unsqueeze(0).to(device)

    # inference
    with torch.no_grad():
        out = model(x)

    # tensor -> image
    out_img = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    out_img = (out_img * 255).astype("uint8")

    # resize back to original size
    out_img = cv2.resize(out_img, (frame.shape[1], frame.shape[0]))

    # RGB -> BGR
    out_img = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)

    # show
    combined = cv2.hconcat([frame, out_img])
    cv2.imshow("Original (Left) | Enhanced (Right)", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
