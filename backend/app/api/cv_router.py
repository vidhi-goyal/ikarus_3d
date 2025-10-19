# backend/app/api/cv_router.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
import io, json
from pathlib import Path
import torch
from torchvision import models, transforms

router = APIRouter(prefix="/cv", tags=["cv"])

MODEL_PATH = Path("backend/models/cv_model.pth")
CLASS_MAP_PATH = Path("backend/models/cv_model.class_map.json")

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

ckpt = torch.load(MODEL_PATH, map_location="cpu")
num_classes = ckpt.get("num_classes", None)
if num_classes is None:
    raise RuntimeError("Checkpoint missing 'num_classes'")

# build model architecture, load weights
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(ckpt["state_dict"])
model.eval()

# load class map
with open(CLASS_MAP_PATH, "r", encoding="utf-8") as f:
    idx_to_label = json.load(f)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@router.post("/predict_from_file")
async def predict_from_file(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {e}")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        pred_idx = int(out.argmax(dim=1).item())
        pred_label = idx_to_label.get(str(pred_idx), "unknown")
        probs = torch.softmax(out, dim=1).squeeze().tolist()
    return {"predicted_index": pred_idx, "predicted_label": pred_label, "probs": probs}

@router.post("/predict_from_url")
async def predict_from_url(body: dict):
    """
    Accepts: { "image_url": "https://..." }
    Downloads image server-side (simple), then predicts.
    """
    import requests
    url = body.get("image_url")
    if not url:
        raise HTTPException(status_code=400, detail="Provide image_url in JSON body")
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch image: {e}")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        pred_idx = int(out.argmax(dim=1).item())
        pred_label = idx_to_label.get(str(pred_idx), "unknown")
        probs = torch.softmax(out, dim=1).squeeze().tolist()
    return {"predicted_index": pred_idx, "predicted_label": pred_label, "probs": probs}
