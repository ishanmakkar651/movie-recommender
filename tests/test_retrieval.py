# tests/test_retrieval.py
import pytest
from src.retrieval.search_faiss import Retriever

def test_retriever_loads():
    r = Retriever()
    # pick any user from mapping
    users = list(r.user2idx.keys())
    assert len(users) > 0
    # retrieve small K
    res = r.retrieve(users[0], k=5)
    assert isinstance(res, list)
