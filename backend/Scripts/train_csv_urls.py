# backend/scripts/train_csv_urls.py
"""
Train ResNet on images loaded from URLs (no permanent download required).
Features:
 - Cached downloads to backend/data/image_cache/
 - Retries + backoff + requests.Session reuse
 - Module-level dataset classes (pickle-safe for DataLoader on Windows)
 - Periodic checkpoint saving
Usage (from repo root, venv active):
    PYTHONPATH=. python -m backend.scripts.train_csv_urls --csv data/intern_data_ikarus.csv --epochs 5 --batch_size 16 --max_images_per_product 1 --num_workers 0
"""

import argparse
import json
import os
import io
import hashlib
from pathlib import Path
from time import sleep
from typing import List, Tuple

import requests
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import pandas as pd
from tqdm import tqdm

# Use the config constant for default model path if available
try:
    from backend.app.config import CV_MODEL_PATH as DEFAULT_MODEL_PATH
except Exception:
    DEFAULT_MODEL_PATH = "backend/models/cv_model.pth"

# ---------------------------
# Image cache + robust loader
# ---------------------------
IMAGE_CACHE_DIR = Path("data/image_cache")
IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_session = None

def get_session():
    """Lazily create a requests.Session with basic retry adapter."""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; TrainingBot/1.0)"})
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        retry = Retry(total=2, backoff_factor=0.3, status_forcelist=(500,502,503,504))
        adapter = HTTPAdapter(max_retries=retry)
        _session.mount("http://", adapter)
        _session.mount("https://", adapter)
    return _session

def _url_to_cache_path(url: str) -> Path:
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    ext = ".jpg"
    low = url.lower()
    if low.endswith(".png"): ext = ".png"
    elif low.endswith(".webp"): ext = ".webp"
    elif low.endswith(".jpeg"): ext = ".jpg"
    return IMAGE_CACHE_DIR / f"{h}{ext}"

def load_image_from_cache_or_url(url: str, timeout=10, max_retries=3, backoff=0.5) -> Image.Image:
    """
    Return a PIL.Image (RGB). Strategy:
      1) If cached file exists -> load from disk
      2) Else try downloading with retries and save to cache
      3) If all fails -> return a small RGB placeholder image
    """
    cache_path = _url_to_cache_path(url)
    # 1) load from cache
    if cache_path.exists() and cache_path.stat().st_size > 200:
        try:
            img = Image.open(cache_path).convert("RGB")
            return img
        except Exception:
            try:
                cache_path.unlink()
            except Exception:
                pass

    session = get_session()
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout, stream=True)
            resp.raise_for_status()
            content = resp.content
            if not content or len(content) < 200:
                last_err = f"content too small ({len(content)} bytes)"
                sleep(backoff * (attempt + 1))
                continue
            try:
                img = Image.open(io.BytesIO(content)).convert("RGB")
            except Exception as e:
                last_err = f"pil_open_failed:{e}"
                sleep(backoff * (attempt + 1))
                continue
            # save to cache best-effort
            try:
                with open(cache_path, "wb") as fw:
                    fw.write(content)
            except Exception:
                pass
            return img
        except Exception as e:
            last_err = str(e)
            sleep(backoff * (attempt + 1))

    # fallback placeholder image (224x224 gray)
    placeholder = Image.new("RGB", (224, 224), color=(127, 127, 127))
    return placeholder

# ---------------------------
# Dataset classes (module-level)
# ---------------------------
class UrlImageDataset(Dataset):
    """
    Dataset that enumerates image URLs and category labels from a DataFrame.
    Expects the DataFrame to have at least image_col and category_col.
    """
    def __init__(self, df: pd.DataFrame, image_col: str = "images", category_col: str = "categories",
                 transform=None, max_images_per_product: int = 1):
        self.transform = transform
        self.rows = []  # list of dicts {url, label_str, product_idx}
        self.label_strings = []  # collect for building map
        df = df.reset_index(drop=True)
        for idx, r in df.iterrows():
            urls = self._parse_images(r.get(image_col, ""))
            if not urls:
                continue
            label_str = self._parse_category(r.get(category_col, ""))
            for i, u in enumerate(urls[:max_images_per_product]):
                self.rows.append({"url": u, "label_str": label_str, "product_idx": idx})
                self.label_strings.append(label_str)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        entry = self.rows[i]
        url = entry["url"]
        label_str = entry["label_str"]
        img = load_image_from_cache_or_url(url)
        if self.transform is not None:
            img = self.transform(img)
        return img, label_str

    @staticmethod
    def _parse_images(field) -> List[str]:
        """Handle list-like strings or comma-separated URLs."""
        if not isinstance(field, str) or field.strip() == "":
            return []
        import ast
        try:
            val = ast.literal_eval(field)
            if isinstance(val, (list, tuple)):
                return [str(x).strip() for x in val if str(x).strip()]
            elif isinstance(val, str):
                return [val.strip()]
        except Exception:
            pass
        parts = [p.strip().strip('"').strip("'") for p in field.split(",")]
        return [p for p in parts if p.startswith("http://") or p.startswith("https://")]

    @staticmethod
    def _parse_category(field) -> str:
        import ast
        if not isinstance(field, str) or field.strip() == "":
            return "unknown"
        try:
            val = ast.literal_eval(field)
            if isinstance(val, (list, tuple)) and len(val) > 0:
                return str(val[0])
        except Exception:
            pass
        return str(field).split(",")[0].strip()


class WrappedDataset(Dataset):
    """
    Wrap base dataset which yields (img, label_str) and map label_str -> label_idx.
    Defined at module level to be picklable by DataLoader workers on Windows.
    """
    def __init__(self, base_dataset: Dataset, label_map: dict):
        self.base = base_dataset
        self.label_map = label_map

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label_str = self.base[idx]
        label_idx = self.label_map.get(str(label_str), 0)
        return img, label_idx

# ---------------------------
# Training function
# ---------------------------
def build_label_map_from_series(series: pd.Series) -> Tuple[dict, dict]:
    """Given a series of label strings, return label_to_idx and idx_to_label."""
    unique = sorted(set([str(x) for x in series if x is not None]))
    label_to_idx = {lab: i for i, lab in enumerate(unique)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}
    return label_to_idx, idx_to_label

def collate_fn(batch):
    imgs, labels = zip(*batch)
    imgs = torch.stack(imgs)
    labels = torch.tensor(labels, dtype=torch.long)
    return imgs, labels

def train(csv_path: str,
          image_col: str = "images",
          category_col: str = "categories",
          epochs: int = 3,
          batch_size: int = 16,
          lr: float = 1e-4,
          max_images_per_product: int = 1,
          model_out: str = DEFAULT_MODEL_PATH,
          num_workers: int = 0,
          checkpoint_every_batches: int = 200):
    print("Loading CSV...", csv_path)
    df = pd.read_csv(csv_path)
    # Build initial label strings from df (first category per product)
    label_strings = []
    for _, r in df.iterrows():
        lab = UrlImageDataset._parse_category(r.get(category_col, ""))
        label_strings.append(lab)
    label_to_idx, idx_to_label = build_label_map_from_series(pd.Series(label_strings))

    # Build base dataset (yields (img, label_str))
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    base_ds = UrlImageDataset(df, image_col=image_col, category_col=category_col,
                              transform=transform, max_images_per_product=max_images_per_product)
    if len(base_ds) == 0:
        print("No images found in dataset. Exiting.")
        return

    # Wrap dataset to map labels to indices
    wrapped = WrappedDataset(base_ds, label_to_idx)
    dl = DataLoader(wrapped, batch_size=batch_size, shuffle=True,
                    num_workers=num_workers, collate_fn=collate_fn, pin_memory=True if torch.cuda.is_available() else False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(label_to_idx)
    print(f"Training on device={device}, num_samples={len(wrapped)}, num_classes={num_classes}")

    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    global_step = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch+1}/{epochs}")
        for imgs, labs in pbar:
            imgs = imgs.to(device)
            labs = labs.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labs)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            global_step += 1
            pbar.set_postfix(loss=epoch_loss / (1 + len(pbar)))
            # periodic checkpoint
            if checkpoint_every_batches and global_step % checkpoint_every_batches == 0:
                ckpt_path = f"{model_out}.ckpt_step{global_step}"
                torch.save({"state_dict": model.state_dict(), "num_classes": num_classes}, ckpt_path)
                print("Saved checkpoint:", ckpt_path)

        print(f"Epoch {epoch+1} avg loss {epoch_loss / max(1, len(dl)):.4f}")

    # final save
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "num_classes": num_classes}, model_out)
    # save class map
    class_map_path = str(Path(model_out).with_suffix(".class_map.json"))
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in idx_to_label.items()}, f, ensure_ascii=False, indent=2)
    print("Saved model:", model_out)
    print("Saved class map:", class_map_path)

# ---------------------------
# CLI
# ---------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="backend/data/intern_data_ikarus.csv")
    parser.add_argument("--image_col", default="images")
    parser.add_argument("--category_col", default="categories")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_images_per_product", type=int, default=1)
    parser.add_argument("--model_out", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers (0 is safe on Windows)")
    parser.add_argument("--checkpoint_every_batches", type=int, default=200, help="Periodic checkpoint every N batches (0 to disable)")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    # set PYTHONPATH externally when using -m; we assume user runs from repo root with PYTHONPATH=.
    train(args.csv, args.image_col, args.category_col, args.epochs, args.batch_size, args.lr,
          args.max_images_per_product, args.model_out, args.num_workers, args.checkpoint_every_batches)
