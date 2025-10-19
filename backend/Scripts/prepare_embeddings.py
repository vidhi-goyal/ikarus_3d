# backend/scripts/prepare_embeddings.py
import os
import numpy as np
import pandas as pd
from backend.app.utils.embeddings import text_to_embedding, FaissIndex, EMBED_DIM
from backend.app.utils.data_loader import load_df
from pathlib import Path
import json

def build_faiss_index(save_every=500):
    df = load_df()
    texts = df["text_for_embedding"].tolist()
    ids = df.index.astype(str).tolist()  # use DataFrame index as id
    batch = 256
    index = FaissIndex(dim=EMBED_DIM)
    for i in range(0, len(texts), batch):
        subset_texts = texts[i:i+batch]
        subset_ids = ids[i:i+batch]
        embs = text_to_embedding(subset_texts)
        index.add(embs, subset_ids)
        print(f"Added batch {i}..{i+len(embs)}")
    print("FAISS index build complete.")
    return index

if __name__ == "__main__":
    build_faiss_index()
