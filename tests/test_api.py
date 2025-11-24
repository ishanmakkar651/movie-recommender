# tests/test_api.py
from fastapi.testclient import TestClient
from src.serve.api import app

client = TestClient(app)

def test_recommend_endpoint():
    resp = client.post("/recommend", json={"userId": 1, "k": 5})
    # response may be empty for unknown user; simply check for proper status code
    assert resp.status_code == 200
