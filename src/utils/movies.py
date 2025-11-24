# src/utils/movies.py
import os
import pandas as pd
from src.utils.config import MOVIELENS_DIR

def load_movies():
    movies_path = os.path.join(MOVIELENS_DIR, "movies.dat")
    
    # FIX: MovieLens datasets contain Latin-1 encoded text
    df = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        encoding="latin-1",   # <-- IMPORTANT FIX
        names=["movieId", "title", "genres"]
    )

    # Convert genres to list
    df["genres"] = df["genres"].apply(lambda g: g.split("|"))
    
    # Build dictionary: movieId -> metadata
    movie_meta = {
        int(row.movieId): {
            "title": row.title,
            "genres": row.genres
        }
        for idx, row in df.iterrows()
    }
    return movie_meta
