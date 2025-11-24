# src/ranking/ranker_inference.py
import os
import joblib
import lightgbm as lgb
import pandas as pd
from src.utils.config import MODEL_DIR

class Ranker:
    def __init__(self):
        meta_path = os.path.join(MODEL_DIR, "ranker_meta.pkl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("ranker_meta.pkl not found. Train ranker first.")

        meta = joblib.load(meta_path)
        self.model_path = meta["model_path"]

        self.model = lgb.Booster(model_file=self.model_path)

    def score(self, userId, candidates):
        """
        candidates: list of tuples (movieId, retrieval_score)
        returns: list of dicts with rank_score included
        """
        movie_ids = [m for m, _ in candidates]
        retrieval_scores = [s for _, s in candidates]

        df = pd.DataFrame({
            "retrieval_score": retrieval_scores,
            "userId": [userId] * len(movie_ids),
            "movieId": movie_ids
        })

        df["userId"] = df["userId"].astype("category")
        df["movieId"] = df["movieId"].astype("category")

        rank_scores = self.model.predict(df)

        result = []
        for (movieId, retr_score), rank_score in zip(candidates, rank_scores):
            result.append({
                "movieId": movieId,
                "retrieval_score": retr_score,
                "rank_score": float(rank_score)
            })
        return result
