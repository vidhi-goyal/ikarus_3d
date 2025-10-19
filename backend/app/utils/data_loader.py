# backend/app/utils/data_loader.py
import pandas as pd
import numpy as np
import os
from pathlib import Path
from ..config import DATA_PATH

def load_df(nrows=None):
    df = pd.read_csv(DATA_PATH, nrows=nrows)
    # Basic normalize columns
    df.columns = [c.strip() for c in df.columns]
    df = df.fillna("")
    # Ensure some expected columns exist; adapt if internal names differ
    for col in ["title", "description", "category", "price", "image"]:
        if col not in df.columns:
            df[col] = ""
    # convert price to numeric (force NaN -> 0)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    # Create a textual field to embed
    df["text_for_embedding"] = (df["title"].astype(str) + " ||| " +
                                df["description"].astype(str) + " ||| " +
                                df["category"].astype(str))
    return df

def sample_preview(n=5):
    df = load_df(nrows=n)
    return df.head(n)

def load_summary():
    df = load_df()
    return {
        "num_products": int(len(df)),
        "brands": int(df["brand"].nunique()) if "brand" in df.columns else None,
        "categories": int(df["category"].nunique()),
        "price_min": float(df["price"].min()),
        "price_max": float(df["price"].max()),
    }
