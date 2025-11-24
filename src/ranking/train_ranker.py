# src/ranking/train_ranker.py
import os
import pandas as pd
import lightgbm as lgb
import joblib
from src.utils.config import MODEL_DIR

def main():
    csv_path = os.path.join(MODEL_DIR, "ranking_train.csv")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError("ranking_train.csv not found. Run build_dataset.py first.")
    
    print("Loading ranking dataset...")
    df = pd.read_csv(csv_path)
    
    print("Preparing features...")
    X = df[["retrieval_score", "userId", "movieId"]]
    y = df["label"]

    # Convert userId and movieId to categorical
    X["userId"] = X["userId"].astype("category")
    X["movieId"] = X["movieId"].astype("category")

    train_data = lgb.Dataset(X, label=y, categorical_feature=["userId", "movieId"])
    
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 32,
        "min_data_in_leaf": 20,
        "verbosity": -1
    }
    
    print("Training LightGBM ranker...")
    model = lgb.train(params, train_data, num_boost_round=200)
    
    # Save model
    model_path = os.path.join(MODEL_DIR, "ranker.txt")
    meta_path = os.path.join(MODEL_DIR, "ranker_meta.pkl")

    model.save_model(model_path)
    joblib.dump({"model_path": model_path}, meta_path)

    print("Saved ranker model to", model_path)
    print("Saved ranker metadata to", meta_path)
    print("Training complete.")

if __name__ == "__main__":
    main()
