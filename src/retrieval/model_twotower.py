# src/retrieval/model_twotower.py
import torch
from torch import nn

class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.user_fc = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU())
        self.item_fc = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU())

    def forward(self, u, i):
        ue = self.user_fc(self.user_emb(u))
        ie = self.item_fc(self.item_emb(i))
        dot = (ue * ie).sum(dim=1)
        return torch.sigmoid(dot)

    def user_vector(self, u):
        if isinstance(u, int):
            u = torch.LongTensor([u])
        return self.user_fc(self.user_emb(u))

    def item_vector(self, i):
        if isinstance(i, int):
            i = torch.LongTensor([i])
        return self.item_fc(self.item_emb(i))
