# backend/app/models/recommender.py
from ..utils.embeddings import text_to_embedding, FaissIndex
from ..utils.data_loader import load_df
import numpy as np

# Load global index once
INDEX = None
DF_CACHE = None

def get_index():
    global INDEX
    if INDEX is None:
        INDEX = FaissIndex()
    return INDEX

def get_df():
    global DF_CACHE
    if DF_CACHE is None:
        DF_CACHE = load_df()
    return DF_CACHE

def hybrid_score(similarity, price_q, price_candidate, same_category, popularity=0.0):
    """
    Combine semantic similarity (similarity in [0,1]) with price closeness, category match, and popularity.
    Return final score to rank by descending.
    """
    # price similarity: use relative closeness (1 - abs diff / max_range)
    max_price = max(price_q, price_candidate, 1.0)
    price_sim = 1.0 - (abs(price_q - price_candidate) / (max_price + 1e-9))
    cat_bonus = 0.1 if same_category else 0.0
    # popularity assumed normalized 0..1
    return 0.6 * similarity + 0.2 * price_sim + 0.1 * popularity + cat_bonus

def recommend_by_text(query_text, top_k=10):
    df = get_df()
    idx = get_index()
    q_emb = text_to_embedding(query_text)
    neighbors = idx.search(q_emb, top_k*3)  # request more, will rank by hybrid
    results = []
    price_q = 0.0
    # If query_text mentions a price like 'under 20', we won't parse NLP price here; keep price = 0
    for pid, sim in neighbors:
        if pid is None: continue
        row = df.loc[int(pid)]
        # compute popularity: use 'popularity' column if exists else 0
        popularity = float(row.get("popularity", 0.0)) if "popularity" in row.index else 0.0
        same_cat = query_text.lower() in (row["category"].lower() or "").lower() or False
        score = hybrid_score(similarity=sim, price_q=price_q, price_candidate=float(row["price"]), same_category=same_cat, popularity=popularity)
        results.append({
            "id": int(pid),
            "title": row["title"],
            "category": row["category"],
            "price": float(row["price"]),
            "image": row["image"],
            "similarity": float(sim),
            "score": float(score),
            "popularity": float(popularity)
        })
    # sort by score descending and return top_k
    results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
    return results_sorted[:top_k]

def recommend_by_product(product_id, top_k=10):
    df = get_df()
    idx = get_index()
    pid = str(product_id)
    # Build embedding for that product text (or use stored)
    if int(pid) not in df.index:
        raise ValueError("product id not found")
    q_text = df.loc[int(pid)]["text_for_embedding"]
    return recommend_by_text(q_text, top_k=top_k)
