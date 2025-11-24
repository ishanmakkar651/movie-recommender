# src/serve/inference_retrieval.py
from src.retrieval.search_faiss import Retriever

_singleton = None

def get_retriever():
    global _singleton
    if _singleton is None:
        _singleton = Retriever()
    return _singleton

def recommend(userId, k=10):
    r = get_retriever()
    return r.retrieve(userId, k)
