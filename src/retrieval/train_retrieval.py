# src/retrieval/train_retrieval.py
import os, zipfile, urllib.request, pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from tqdm import tqdm
from src.retrieval.model_twotower import TwoTower
from src.utils.config import MODEL_DIR, MOVIELENS_DIR

DATA_URL = "http://files.grouplens.org/datasets/movielens/ml-1m.zip"

def download_movielens(dest_folder):
    if not os.path.exists(dest_folder):
        print("Downloading MovieLens 1M...")
        urllib.request.urlretrieve(DATA_URL, "ml-1m.zip")
        with zipfile.ZipFile("ml-1m.zip", "r") as z:
            z.extractall(os.path.dirname(dest_folder))
        print("Downloaded and extracted.")

class InteractionDataset(Dataset):
    def __init__(self, df):
        self.u = df.u_idx.values.astype(np.int64)
        self.i = df.m_idx.values.astype(np.int64)
        self.y = (df.rating.values >= 4).astype(np.float32)
    def __len__(self): return len(self.u)
    def __getitem__(self, idx):
        return self.u[idx], self.i[idx], self.y[idx]

def main(epochs=5, emb_dim=64, batch_size=1024):
    download_movielens(MOVIELENS_DIR)
    ratings = pd.read_csv(os.path.join(MOVIELENS_DIR, "ratings.dat"),
                          sep="::", engine="python",
                          names=["userId","movieId","rating","timestamp"])
    users = ratings.userId.unique()
    movies = ratings.movieId.unique()
    user2idx = {u:i for i,u in enumerate(users)}
    movie2idx = {m:i for i,m in enumerate(movies)}
    ratings['u_idx'] = ratings.userId.map(user2idx)
    ratings['m_idx'] = ratings.movieId.map(movie2idx)

    n_users = len(user2idx)
    n_items = len(movie2idx)
    print("n_users", n_users, "n_items", n_items)

    train_df, _ = train_test_split(ratings, test_size=0.2, random_state=42)
    train_ds = InteractionDataset(train_df)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoTower(n_users=n_users, n_items=n_items, emb_dim=emb_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()

    for epoch in range(epochs):
        model.train()
        tot = 0.0
        for u,i,y in tqdm(loader, desc=f"Epoch {epoch}"):
            u = u.to(device); i = i.to(device); y = y.to(device)
            opt.zero_grad()
            pred = model(u,i)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            tot += loss.item() * u.size(0)
        print(f"Epoch {epoch} avg_loss {tot/len(loader.dataset):.6f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "twotower.pth"))
    meta = {"user2idx": user2idx, "movie2idx": movie2idx, "n_users": n_users, "n_items": n_items}
    with open(os.path.join(MODEL_DIR, "mappings.pkl"), "wb") as f:
        pickle.dump(meta, f)
    print("Saved model and mappings to", MODEL_DIR)

if __name__ == "__main__":
    main()
