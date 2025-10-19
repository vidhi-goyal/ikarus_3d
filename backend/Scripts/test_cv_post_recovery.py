# backend/scripts/test_cv_post_recovery.py
import json
from pathlib import Path
import torch
from torchvision import models, transforms
from PIL import Image

MODEL_PATH = Path("backend/models/cv_model.pth")
CLASS_MAP = Path("backend/models/cv_model.class_map.json")
IMG_CACHE = Path("data/image_cache")

if not MODEL_PATH.exists():
    raise SystemExit("Model file not found: " + str(MODEL_PATH))
if not CLASS_MAP.exists():
    raise SystemExit("Class map not found: " + str(CLASS_MAP))
# pick a cached image for test
imgs = list(IMG_CACHE.glob("*.jpg"))
if not imgs:
    print("No cached images found in:", IMG_CACHE)
else:
    img_path = imgs[0]
    print("Testing with image:", img_path)

ckpt = torch.load(MODEL_PATH, map_location="cpu")
num_classes = ckpt.get("num_classes", None)
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes or 1)
model.load_state_dict(ckpt["state_dict"])
model.eval()

with open(CLASS_MAP, "r", encoding="utf-8") as f:
    idx_to_label = json.load(f)

if imgs:
    img = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        pred_idx = int(out.argmax(dim=1).item())
        print("Predicted index:", pred_idx, "label:", idx_to_label.get(str(pred_idx), "UNKNOWN"))
