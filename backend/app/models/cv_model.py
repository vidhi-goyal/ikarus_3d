# backend/app/models/cv_model.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from ..config import CV_MODEL_PATH
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model(num_classes):
    model = models.resnet18(pretrained=True)
    # replace final layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

# Prediction util given image path (local or URL)
def load_image_from_path(img_path, size=224):
    if img_path.startswith("http://") or img_path.startswith("https://"):
        import requests
        from io import BytesIO
        resp = requests.get(img_path, timeout=10)
        img = Image.open(BytesIO(resp.content)).convert("RGB")
    else:
        img = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0).to(device)

def predict_image_category(image_path, class_map_path=None):
    # class_map_path -> json mapping idx->label
    if not Path(CV_MODEL_PATH).exists():
        return {"error": "model not trained yet"}
    # load class_map
    class_map = None
    if class_map_path and Path(class_map_path).exists():
        import json
        class_map = json.load(open(class_map_path))
    model_state = torch.load(CV_MODEL_PATH, map_location=device)
    num_classes = len(class_map) if class_map else model_state.get("num_classes", 100)
    model = get_model(num_classes)
    model.load_state_dict(model_state["state_dict"])
    model.to(device).eval()
    tensor = load_image_from_path(image_path)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)
        conf, idx = torch.max(probs, dim=1)
        idx = int(idx.item())
        conf = float(conf.item())
        label = class_map.get(str(idx), str(idx)) if class_map else str(idx)
        return {"label": label, "confidence": conf}
