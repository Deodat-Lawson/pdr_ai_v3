import os
from typing import List, Optional

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = os.getenv("MODEL_NAME", "CSHaitao/SAILER_en")
API_TOKEN = os.getenv("API_TOKEN", "")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="SAILER Inference Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ---- load model/tokenizer ----
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()
except Exception as e:
    raise RuntimeError(f"Model load failed: {e}")

# ---- utils ----
def require_auth(authorization: Optional[str]):
    if not API_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid auth")
    token = authorization.split(" ", 1)[1]
    if token != API_TOKEN:
        raise HTTPException(status_code=403, detail="Forbidden")

def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # mask padding tokens, then average
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

# ---- schemas ----
class EncodeRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1)
    max_length: int = Field(512, ge=8, le=4096)
    normalize: bool = True  # L2-normalize vectors (useful for cosine)

class EncodeResponse(BaseModel):
    vectors: List[List[float]]
    dim: int
    model: str

class ScoreRequest(BaseModel):
    query: str
    docs: List[str] = Field(..., min_items=1)
    max_length: int = Field(512, ge=8, le=4096)
    normalize: bool = True   # if True, use cosine; else dot product

class ScoreResponse(BaseModel):
    scores: List[float]  # aligned with docs order
    model: str

# ---- routes ----
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}

@app.post("/encode", response_model=EncodeResponse)
def encode(req: EncodeRequest, authorization: Optional[str] = Header(None)):
    require_auth(authorization)
    try:
        with torch.inference_mode():
            batch = tokenizer(
                req.texts,
                padding=True,
                truncation=True,
                max_length=req.max_length,
                return_tensors="pt",
            )
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            # SAILER is encoder-style; use last_hidden_state for pooling
            vecs = mean_pool(outputs.last_hidden_state, batch["attention_mask"])
            if req.normalize:
                vecs = F.normalize(vecs, p=2, dim=1)
            vecs_cpu = vecs.detach().cpu().to(dtype=torch.float32).numpy()
        return {
            "vectors": [row.tolist() for row in vecs_cpu],
            "dim": int(vecs_cpu.shape[1]),
            "model": MODEL_NAME,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"encode failed: {e}")

@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest, authorization: Optional[str] = Header(None)):
    require_auth(authorization)
    try:
        texts = [req.query] + req.docs
        with torch.inference_mode():
            batch = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=req.max_length,
                return_tensors="pt",
            )
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            vecs = mean_pool(outputs.last_hidden_state, batch["attention_mask"])
            if req.normalize:
                vecs = F.normalize(vecs, p=2, dim=1)
            q = vecs[0:1]           # (1, d)
            d = vecs[1:]            # (n, d)
            if req.normalize:
                # cosine similarity == dot product for normalized vectors
                sims = (q @ d.T).squeeze(0)  # (n,)
            else:
                sims = (q @ d.T).squeeze(0)
            scores = sims.detach().cpu().to(dtype=torch.float32).tolist()
        return {"scores": scores, "model": MODEL_NAME}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"score failed: {e}")
