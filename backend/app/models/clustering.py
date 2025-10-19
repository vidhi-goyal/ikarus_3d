# backend/app/models/clustering.py
import numpy as np
from sklearn.cluster import KMeans
import hdbscan
from ..utils.embeddings import text_to_embedding
from ..utils.data_loader import load_df

def kmeans_cluster(n_clusters=20, sample_n=None):
    df = load_df(nrows=sample_n)
    texts = df["text_for_embedding"].tolist()
    embs = text_to_embedding(texts)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(embs)
    df["cluster_label"] = labels
    return df, kmeans

def hdbscan_cluster(min_cluster_size=15):
    df = load_df()
    texts = df["text_for_embedding"].tolist()
    embs = text_to_embedding(texts)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = clusterer.fit_predict(embs)
    df["cluster_label"] = labels
    return df, clusterer
