# backend/scripts/generate_class_map_and_verify.py
"""
Build a class map (idx -> label) from CSV categories and verify the model checkpoint.
Writes:
  backend/models/cv_model.class_map.json
Requires: python environment with torch and pandas (same venv used for training).
Run:
  (from repo root) $Env:PYTHONPATH="." ; python -m backend.scripts.generate_class_map_and_verify
"""

import ast
import json
from pathlib import Path
import pandas as pd
import torch
from torchvision import models

# Paths (adjust if your CSV is elsewhere)
CSV_PATH = Path("data/intern_data_ikarus.csv")  # relative to repo root
MODEL_PATH = Path("backend/models/cv_model.pth")
CLASS_MAP_OUT = Path("backend/models/cv_model.class_map.json")

def parse_category_field(field):
    if not isinstance(field, str) or field.strip() == "":
        return "unknown"
    try:
        val = ast.literal_eval(field)
        if isinstance(val, (list, tuple)) and len(val) > 0:
            return str(val[0]).strip()
    except Exception:
        pass
    # fallback: split on common separators
    for sep in ["|", ">", ",", "•", "/"]:
        if sep in field:
            return field.split(sep)[0].strip()
    return field.strip()

def build_label_map_from_csv(csv_path: Path, category_col_candidates=None):
    if category_col_candidates is None:
        category_col_candidates = ["category","categories","cat","department"]
    df = pd.read_csv(csv_path)
    # pick column that exists
    cat_col = None
    for c in category_col_candidates:
        if c in df.columns:
            cat_col = c
            break
    if cat_col is None:
        # fallback: choose first column that contains 'cat' substring
        for c in df.columns:
            if "cat" in c.lower():
                cat_col = c
                break
    if cat_col is None:
        # if still not found, make everything unknown
        labels = ["unknown"]
    else:
        labels = []
        for val in df[cat_col].fillna("").astype(str).tolist():
            lab = parse_category_field(val)
            labels.append(lab)
    # unique sorted order (training used sorted(set(...))) — we replicate that
    uniq = sorted(set(labels))
    label_to_idx = {lab: i for i, lab in enumerate(uniq)}
    idx_to_label = {str(i): lab for lab, i in label_to_idx.items()}
    return idx_to_label, cat_col

def verify_and_write_class_map():
    # 1) build class map
    csv_path = CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at: {csv_path}")
    idx_to_label, used_col = build_label_map_from_csv(csv_path)
    # write json
    CLASS_MAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASS_MAP_OUT, "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, indent=2, ensure_ascii=False)
    print(f"Wrote class map to {CLASS_MAP_OUT} (derived from CSV column: '{used_col}')")
    # 2) verify model
    if not MODEL_PATH.exists():
        print(f"Warning: model not found at {MODEL_PATH}")
        return
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    num_classes = ckpt.get("num_classes", None)
    if num_classes is None:
        print("Warning: checkpoint has no 'num_classes' field. It may still work but check manually.")
    else:
        print("Checkpoint reports num_classes =", num_classes)
        print("Class map entries =", len(idx_to_label))
        if int(num_classes) != len(idx_to_label):
            print("⚠️  MISMATCH: num_classes in checkpoint != number of labels derived from CSV.")
            print("This may happen if training used a different label ordering or filtered categories.")
            print("You can still use the model, but predictions -> labels mapping may be incorrect.")
    print("Done.")

if __name__ == "__main__":
    verify_and_write_class_map()
