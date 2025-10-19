# backend/app/utils/embeddings.py
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os
import pickle
from pathlib import Path
from ..config import BASE_DIR, USE_PINECONE

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384  # for that model
EMBED_CACHE = Path(BASE_DIR) / "embeddings" 
EMBED_CACHE.mkdir(parents=True, exist_ok=True)

_model = None

def get_embed_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model

def text_to_embedding(texts):
    """
    texts: list[str] or str
    returns numpy array (n, d)
    """
    model = get_embed_model()
    single = False
    if isinstance(texts, str):
        texts = [texts]
        single = True
    embs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embs[0] if single else embs

# FAISS manager for local index
class FaissIndex:
    def __init__(self, dim=EMBED_DIM, index_path=None):
        self.dim = dim
        self.index_path = Path(index_path or (EMBED_CACHE / "faiss_index.bin"))
        self.ids_path = Path(index_path or (EMBED_CACHE / "ids.pkl"))
        self.index = None
        self.ids = []  # list of ids aligned with index positions
        self._load()
    def _load(self):
        if self.index_path.exists() and self.ids_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.ids_path, "rb") as f:
                self.ids = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.dim)  # inner-product for cosine after normalization
            self.ids = []
    def add(self, vectors, ids):
        # vectors: numpy array (n, d)
        # ids: list of identifiers (strings or ints) — we store them externally
        assert vectors.shape[1] == self.dim
        # Normalize to unit length for cosine with inner product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms==0] = 1
        vecs = vectors / norms
        self.index.add(vecs.astype('float32'))
        self.ids.extend(ids)
        self._save()
    def _save(self):
        faiss.write_index(self.index, str(self.index_path))
        import pickle
        with open(self.ids_path, "wb") as f:
            pickle.dump(self.ids, f)
    def search(self, query_vec, top_k=10):
        # query_vec: (d,) or (1,d)
        q = np.array(query_vec, dtype='float32').reshape(1, -1)
        q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        D, I = self.index.search(q_norm, top_k)
        # map indices to ids
        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.ids):
                results.append((None, 0.0))
            else:
                results.append((self.ids[idx], float(dist)))
        return results
