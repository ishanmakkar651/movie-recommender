# src/serve/api.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import torch
import numpy as np
import faiss
import pickle
import os

from src.retrieval.model_twotower import TwoTower
from src.ranking.load_ranker import load_ranker
from src.utils.movies import load_movies


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],         # allow frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Request Body Schema
# ============================================================

class RecommendRequest(BaseModel):
    userId: int
    k: int


# ============================================================
# Load Movie Metadata
# ============================================================

print("Loading metadata...")
movie_meta = load_movies()    # dict: movieId → {title, genres}


# ============================================================
# Load Two-Tower Model
# ============================================================

print("Loading TwoTower model...")

twotower = TwoTower(
    n_users=6040,   # EXACT shape of trained checkpoint
    n_items=3706,   # EXACT shape of trained checkpoint
    emb_dim=64
)

twotower_path = "model/twotower.pth"
twotower.load_state_dict(torch.load(twotower_path, map_location="cpu"))
twotower.eval()


# ============================================================
# Load FAISS Index
# ============================================================

print("Loading FAISS index...")
faiss_index = faiss.read_index("model/faiss_index.index")


# ============================================================
# Load LightGBM Ranker
# ============================================================

print("Loading LightGBM ranker...")
ranker, ranker_meta = load_ranker()


# ============================================================
# RECOMMENDATION API
# ============================================================

@app.post("/recommend")
def recommend(payload: RecommendRequest):

    user_id = payload.userId
    k = payload.k

    # ---------------------------------------------------------
    # 1) Compute user vector
    # ---------------------------------------------------------
    uv = twotower.user_vector(user_id).detach().numpy().astype("float32")

    # ---------------------------------------------------------
    # 2) Retrieve initial top-K via FAISS
    # ---------------------------------------------------------
    scores, ids = faiss_index.search(uv, k + 20)   # overfetch to avoid duplicates

    candidates = []

    # ---------------------------------------------------------
    # 3) Rank each candidate using LightGBM
    # ---------------------------------------------------------
    for score, mid in zip(scores[0], ids[0]):
        if mid < 0:
            continue

        # Feature order used during training:
        # [ userId, movieId, retrieval_score ]
        features = np.array([[user_id, mid, score]], dtype=float)
        rscore = float(ranker.predict(features)[0])

        meta = movie_meta.get(int(mid), {"title": "N/A", "genres": []})

        candidates.append({
            "movieId": int(mid),
            "title": meta["title"],
            "genres": meta["genres"],
            "retrieval_score": float(score),
            "rank_score": rscore
        })

    # ---------------------------------------------------------
    # 4) Sort by rank score (descending)
    # ---------------------------------------------------------
    ranked = sorted(candidates, key=lambda x: -x["rank_score"])

    # ---------------------------------------------------------
    # 5) Remove duplicates while preserving order
    # ---------------------------------------------------------
    unique = []
    seen = set()

    for item in ranked:
        mid = item["movieId"]
        if mid not in seen:
            unique.append(item)
            seen.add(mid)

        if len(unique) == k:
            break

    # ---------------------------------------------------------
    # 6) If still fewer than k, pad with more FAISS results
    # ---------------------------------------------------------
    if len(unique) < k:
        needed = k - len(unique)
        scores2, ids2 = faiss_index.search(uv, k + needed + 20)

        for mid in ids2[0]:
            if mid < 0:
                continue
            if mid not in seen and mid in movie_meta:
                unique.append({
                    "movieId": int(mid),
                    "title": movie_meta[mid]["title"],
                    "genres": movie_meta[mid]["genres"],
                    "retrieval_score": 0.0,
                    "rank_score": 0.0
                })
                seen.add(mid)
            if len(unique) == k:
                break

    # ---------------------------------------------------------
    # 7) Final exactly-k list
    # ---------------------------------------------------------
    final = unique[:k]

    return {
        "userId": user_id,
        "recommendations": final
    }
