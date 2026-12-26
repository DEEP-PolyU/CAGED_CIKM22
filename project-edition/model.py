"""CAGED. Parameter names are compatible with the public CIKM 2022 checkpoint."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class GraphAttentionLayer1(nn.Module):
    """Attention over each centre triple and the triples incident on one endpoint."""

    def __init__(self, width, dropout, alpha, mu):
        super().__init__()
        self.dropout = dropout
        self.mu = mu
        self.W = nn.Parameter(torch.empty(width, width))
        self.a = nn.Parameter(torch.empty(2 * width, 1))
        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, encoded):
        h = encoded @ self.W
        # Equivalent to concatenating every neighbour with a copy of the centre.
        left, right = self.a.chunk(2, dim=0)
        logits = self.leakyrelu(h @ left + h[:, :1] @ right)
        gated = F.relu(logits.softmax(dim=1) - self.mu)
        weights = F.dropout(gated, self.dropout, self.training)
        return torch.bmm(weights.transpose(1, 2), h).squeeze(1)


class BiLSTM_Attention(nn.Module):
    def __init__(self, entities, relations, dim=100, hidden=100, layers=2,
                 dropout=0.2, alpha=0.2, mu=0.005, lam=0.1):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, layers, batch_first=True, bidirectional=True)
        self.attention = GraphAttentionLayer1(6 * hidden, dropout, alpha, mu)
        self.ent_embeddings = nn.Embedding(entities, dim)
        self.rel_embeddings = nn.Embedding(relations, dim)
        bound = 6 / sqrt(dim)
        for embedding in (self.ent_embeddings, self.rel_embeddings):
            nn.init.uniform_(embedding.weight, -bound, bound)
        self.lam = lam

    def forward(self, triples, views):
        """One error score per centre. views [B, 2, K+1] contains indices into triples."""
        # Encode each distinct triple ID once, including centres shared by both views.
        ids, inverse = torch.unique(views.reshape(-1), return_inverse=True)
        h, r, t = triples[ids].unbind(dim=-1)
        sequence = torch.stack((self.ent_embeddings(h), self.rel_embeddings(r),
                                self.ent_embeddings(t)), dim=1)
        states, _ = self.lstm(sequence)
        states = states.flatten(1)[inverse].reshape(*views.shape, -1)
        head, relation, tail = states[:, 0, 0].chunk(3, dim=1)
        z_head, z_tail = self.attention(states.flatten(0, 1)).reshape(len(views), 2, -1).unbind(1)
        return (torch.linalg.vector_norm(head + relation - tail, dim=1)
                + self.lam * torch.linalg.vector_norm(z_head - z_tail, dim=1))
