# Product Recommendation / Analytics Web App

## Overview
This repository implements:
- Data ingestion & preprocessing
- Embeddings (SentenceTransformers) + FAISS local index
- Semantic recommender with hybrid scoring (price, category, popularity)
- Clustering (KMeans/HDBSCAN)
- CV model (ResNet18 fine-tune) to predict categories from product images
- GenAI integration via LangChain/OpenAI for creative descriptions
- FastAPI backend and React frontend (chat + analytics)
- Notebooks for training and analytics

## Requirements
- Python 3.9+
- Node.js 16+
- GPU optional for CV training

## Setup (backend)
1. Create a venv and install:
```bash
python -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
Build FAISS index:

2.python -m backend.scripts.prepare_embeddings


3. Train CV:

python -m backend.scripts.train_cv --data_dir backend/data/images --epochs 5


4.Start backend:

uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

5.Setup (frontend)

cd frontend

npm install

REACT_APP_API_BASE=http://localhost:8000/api npm start

Usage

Open frontend at http://localhost:3000

Use Chat UI to request recommendations.

API endpoints:

POST /api/recommend body { "prompt": "..." } or { "product_id": 12 }.

GET /api/analytics returns dataset summary.

POST /api/embed with { "text": "..." }.

POST /api/cv/predict with { "image_url": "..." }.