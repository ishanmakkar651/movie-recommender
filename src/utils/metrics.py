# src/utils/metrics.py
import numpy as np

def recall_at_k(true_items, pred_items, k):
    if not true_items:
        return 0.0
    pred_k = pred_items[:k]
    return len(set(true_items) & set(pred_k)) / len(true_items)

def ndcg_at_k(true_items, pred_items, k):
    dcg = 0.0
    idcg = 0.0
    for i, p in enumerate(pred_items[:k]):
        if p in true_items:
            dcg += 1.0 / np.log2(i+2)
    for i in range(min(len(true_items), k)):
        idcg += 1.0 / np.log2(i+2)
    return dcg / idcg if idcg > 0 else 0.0
