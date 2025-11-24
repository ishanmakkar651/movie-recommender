# src/serve/schemas.py
from pydantic import BaseModel

class RecommendReq(BaseModel):
    userId: int
    k: int = 10

class RecommendResp(BaseModel):
    userId: int
    recs: list
    scores: list
