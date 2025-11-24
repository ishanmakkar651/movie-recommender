# src/retrieval/build_faiss.py
import os, pickle
import numpy as np
import torch
import faiss
from src.retrieval.model_twotower import TwoTower
from src.utils.config import MODEL_DIR

def main(batch=512):
    meta_path = os.path.join(MODEL_DIR, "mappings.pkl")
    if not os.path.exists(meta_path):
        raise FileNotFoundError("mappings.pkl not found. Run training first.")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    n_items = meta["n_items"]
    n_users = meta["n_users"]

    model = TwoTower(n_users=n_users, n_items=n_items, emb_dim=64)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "twotower.pth"), map_location="cpu"))
    model.eval()

    embs = []
    with torch.no_grad():
        for start in range(0, n_items, batch):
            ids = torch.arange(start, min(n_items, start + batch), dtype=torch.long)
            e = model.item_vector(ids).numpy()
            embs.append(e)
    item_embs = np.vstack(embs).astype('float32')
    print("Item embeddings shape:", item_embs.shape)
    faiss.normalize_L2(item_embs)
    d = item_embs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(item_embs)
    index_path = os.path.join(MODEL_DIR, "faiss_index.index")
    faiss.write_index(index, index_path)
    print("Saved FAISS index to", index_path)

if __name__ == "__main__":
    main()
