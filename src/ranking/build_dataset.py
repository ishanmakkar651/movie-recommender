# src/ranking/build_dataset.py
"""
Build ranking dataset using:
- top-K retrieved candidates per user (FAISS)
- actual ratings as labels (>=4 → positive)
"""

import os
import pandas as pd
from src.retrieval.search_faiss import Retriever
from src.utils.config import MOVIELENS_DIR, MODEL_DIR

def main(topk=200, max_users=2000):
    print("Building ranking dataset...")

    ratings_path = os.path.join(MOVIELENS_DIR, "ratings.dat")
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["userId", "movieId", "rating", "timestamp"]
    )

    retriever = Retriever()
    user_groups = ratings.groupby("userId")

    users = list(user_groups.groups.keys())[:max_users]

    rows = []
    for u in users:
        # get retrieved candidates
        cand = retriever.retrieve(u, k=topk)   # list of (movieId, score)

        pos_set = set(
            user_groups.get_group(u)
            .query("rating >= 4")
            .movieId
            .tolist()
        )

        for movieId, score in cand:
            label = 1 if movieId in pos_set else 0
            rows.append({
                "userId": u,
                "movieId": movieId,
                "retrieval_score": score,
                "label": label
            })

    df = pd.DataFrame(rows)

    out_path = os.path.join(MODEL_DIR, "ranking_train.csv")
    df.to_csv(out_path, index=False)

    print(f"Ranking dataset saved to: {out_path}")
    print(f"Total samples: {len(df)}")

if __name__ == "__main__":
    main()
