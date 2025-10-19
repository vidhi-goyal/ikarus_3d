# backend/app/api/recommend.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..models.recommender import recommend_by_text, recommend_by_product
from ..models.cv_model import predict_image_category
from ..utils.data_loader import load_summary

router = APIRouter()

class RecommendRequest(BaseModel):
    prompt: str = None
    product_id: int = None
    top_k: int = 6

@router.post("/recommend")
async def recommend(req: RecommendRequest):
    if req.prompt:
        results = recommend_by_text(req.prompt, top_k=req.top_k)
        return {"source": "text", "results": results}
    elif req.product_id is not None:
        try:
            results = recommend_by_product(req.product_id, top_k=req.top_k)
            return {"source": "product", "results": results}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    else:
        raise HTTPException(status_code=400, detail="Provide either 'prompt' or 'product_id'")

@router.get("/analytics")
async def analytics():
    return load_summary()

class EmbedRequest(BaseModel):
    text: str

@router.post("/embed")
async def embed(req: EmbedRequest):
    from ..utils.embeddings import text_to_embedding
    emb = text_to_embedding(req.text)
    return {"embedding": emb.tolist()}

class CVRequest(BaseModel):
    image_url: str

@router.post("/cv/predict")
async def cv_predict(req: CVRequest):
    res = predict_image_category(req.image_url)
    return res
