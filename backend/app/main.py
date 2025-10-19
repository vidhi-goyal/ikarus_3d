# backend/app/main.py (only show modified part)
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# existing imports...
from .api import recommend as recommend_router

# new: import cv_router
from .api import cv_router

app = FastAPI(title="Product Reco API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.include_router(recommend_router.router, prefix="/api")
app.include_router(cv_router.router, prefix="/api")   # <--- add this line
