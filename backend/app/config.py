# backend/app/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = os.getenv("DATA_PATH", str(BASE_DIR / "data" / "intern_data_ikarus.csv"))

# Embedding / vector DB config
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENV = os.getenv("PINECONE_ENV", "")
USE_PINECONE = bool(PINECONE_API_KEY and PINECONE_ENV)

# GenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# CV training
CV_MODEL_DIR = os.getenv("CV_MODEL_DIR", str(BASE_DIR / "models"))
os.makedirs(CV_MODEL_DIR, exist_ok=True)
CV_MODEL_PATH = os.path.join(CV_MODEL_DIR, "cv_model.pth")
