"""PyTorch implementation of the MGCL architecture for the local ranking protocol."""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn


def graph_tensor(train):
    graph = sp.bmat([[None, train], [train.T, None]], format="csr")
    graph = graph + sp.eye(graph.shape[0], dtype=np.float32)
    degrees = np.asarray(graph.sum(1)).ravel()
    graph = (sp.diags(degrees**-0.5) @ graph @ sp.diags(degrees**-0.4)).tocoo()
    indices = torch.as_tensor(np.vstack((graph.row, graph.col)), dtype=torch.long)
    return (
        torch.sparse_coo_tensor(indices, graph.data, graph.shape, check_invariants=True)
        .coalesce()
        .cuda()
    )


class Pilot(nn.Module):
    def __init__(self, shape, features, graph, dim):
        super().__init__()
        self.users, self.items = shape
        self.features = features
        self.graph = graph
        self.user = nn.Parameter(torch.empty(3, self.users, dim))
        self.item = nn.Parameter(torch.empty(self.items, dim))
        self.projections = nn.ModuleList(
            nn.Linear(x.shape[1], dim, bias=False) for x in features
        )
        with torch.no_grad():
            for view in self.user:
                nn.init.xavier_uniform_(view)
            nn.init.xavier_uniform_(self.item)
            for layer in self.projections:
                nn.init.xavier_uniform_(layer.weight)

    def encode(self):
        raw = [self.item] + [
            layer(x) for layer, x in zip(self.projections, self.features)
        ]
        out = []
        for k, items in enumerate(raw):
            nodes = torch.cat([self.user[k], items])
            for _ in range(4 if k == 0 else 1):
                nodes = torch.sparse.mm(self.graph, nodes)
            out.append(nodes.split([self.users, self.items]))
        return raw, out

    def ranking_loss(self, users, pos, neg):
        raw, views = self.encode()
        loss = 0
        for k, (u, i) in enumerate(views):
            gap = (u[users] * (i[pos] - i[neg])).sum(1)
            norm = (
                self.user[k, users].square()
                + raw[k][pos].square()
                + raw[k][neg].square()
            )
            loss = (
                loss
                + F.softplus(-gap).mean()
                + (0.0005 if k == 0 else 0.00005) * norm.sum(1).mean()
            )
        return loss

    def contrast_loss(self, users, pos, weights):
        item_views = [self.item[pos]] + [
            layer(x[pos]) for layer, x in zip(self.projections, self.features)
        ]
        item_weights = weights[pos]
        loss = 0
        for is_item, views in enumerate((self.user[:, users], item_views)):
            shared, visual, text = [F.normalize(view) for view in views]
            for a, b, modality in (
                (shared, visual, 0),
                (shared, text, 1),
                (visual, text, None),
            ):
                logits = (a @ b.T) / 0.04
                labels = torch.arange(len(pos), device=pos.device)
                terms = F.cross_entropy(logits, labels, reduction="none")
                terms = terms + F.cross_entropy(logits.T, labels, reduction="none")
                if is_item and modality is not None:
                    w = item_weights[:, modality]
                    terms = terms * (w / w.mean())
                loss = loss + terms.mean()
        return loss


def batches(train, rng, size):
    lengths = np.diff(train.indptr)
    for _ in range(train.nnz // size + 1):
        users = rng.choice(train.shape[0], size, replace=False)
        pos = train.indices[train.indptr[users] + rng.integers(lengths[users])]
        neg = rng.integers(train.shape[1], size=size)
        while True:
            collision = np.asarray(train[users, neg]).ravel() > 0
            if not collision.any():
                break
            neg[collision] = rng.integers(train.shape[1], size=collision.sum())
        yield torch.as_tensor(
            np.stack([users, pos, neg]), device="cuda", dtype=torch.long
        )


def metrics_for(top, valid):
    users = np.repeat(np.arange(len(top)), 20)
    hits = np.asarray(valid[users, top.flatten()]).reshape(top.shape)
    counts = np.diff(valid.indptr)
    discounts = 1 / np.log2(np.arange(2, 22))
    ndcg = (hits @ discounts) / discounts.cumsum()[counts.clip(max=20) - 1]
    return np.column_stack([ndcg, hits.sum(1) / counts])
