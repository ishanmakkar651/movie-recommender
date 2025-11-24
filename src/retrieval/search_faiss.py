# src/retrieval/search_faiss.py
import os, pickle
import numpy as np
import faiss
import torch
from src.retrieval.model_twotower import TwoTower
from src.utils.config import MODEL_DIR

class Retriever:
    def __init__(self):
        meta_path = os.path.join(MODEL_DIR, "mappings.pkl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("mappings.pkl not found. Run training first.")
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)
        self.n_users = self.meta["n_users"]
        self.n_items = self.meta["n_items"]
        self.user2idx = self.meta["user2idx"]
        self.movie2idx = self.meta["movie2idx"]
        self.idx2movie = {v:k for k,v in self.movie2idx.items()}

        self.model = TwoTower(n_users=self.n_users, n_items=self.n_items, emb_dim=64)
        self.model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "twotower.pth"), map_location="cpu"))
        self.model.eval()

        self.index = faiss.read_index(os.path.join(MODEL_DIR, "faiss_index.index"))

    def get_user_vector(self, userId):
        if userId not in self.user2idx:
            return None
        u_idx = self.user2idx[userId]
        with torch.no_grad():
            ue = self.model.user_vector(torch.LongTensor([u_idx])).numpy().astype('float32')
        faiss.normalize_L2(ue)
        return ue

    def retrieve(self, userId, k=10):
        ue = self.get_user_vector(userId)
        if ue is None:
            return []
        D, I = self.index.search(ue, k)
        recs = [int(self.idx2movie[int(i)]) for i in I[0]]
        scores = D[0].tolist()
        return list(zip(recs, scores))
