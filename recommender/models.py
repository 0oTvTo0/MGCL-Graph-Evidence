"""Matched training/evaluation interface. FREEDOM follows enoche/MMRec freedom.py.
For the zero auxiliary loss configuration the feature encoders are unnecessary.
"""

import mgcl as pilot
import torch
from torch import nn
from torch.nn import functional as F


def bipartite(edges, shape):
    u, i = edges
    du = torch.bincount(u, minlength=shape[0]).float()
    di = torch.bincount(i, minlength=shape[1]).float()
    w = (du[u] * di[i]).rsqrt()
    forward = torch.stack([u, i + shape[0]])
    indices = torch.cat([forward, forward.flip(0)], dim=1)
    adj = torch.sparse_coo_tensor(indices, w.repeat(2), (sum(shape),) * 2)
    return adj.coalesce(), w


class GraphCF(nn.Module):
    def __init__(self, train, features, freedom):
        super().__init__()
        self.shape = train.shape
        self.freedom = freedom
        self.u = nn.Parameter(torch.empty(train.shape[0], 64))
        self.i = nn.Parameter(torch.empty(train.shape[1], 64))
        nn.init.xavier_uniform_(self.u)
        nn.init.xavier_uniform_(self.i)
        self.edges = torch.stack(
            [
                torch.as_tensor(a, dtype=torch.long, device="cuda")
                for a in train.nonzero()
            ]
        )
        self.graph, self.w = bipartite(self.edges, train.shape)
        if freedom:
            pairs = []
            for x in features:
                ids = (x @ x.T).topk(10, dim=1).indices
                rows = torch.arange(len(x), device="cuda").repeat_interleave(10)
                index = torch.stack([rows, ids.flatten()])
                pairs.append(
                    torch.sparse_coo_tensor(
                        index,
                        torch.full_like(rows, 0.1, dtype=torch.float32),
                        (len(x), len(x)),
                    ).coalesce()
                )
            self.content = (0.1 * pairs[0] + 0.9 * pairs[1]).coalesce()

    def begin_epoch(self):
        self.masked = self.graph
        if self.freedom:
            keep = torch.multinomial(self.w, int(len(self.w) * 0.2))
            self.masked, _ = bipartite(self.edges[:, keep], self.shape)

    def forward(self):
        adj = self.masked if self.training else self.graph
        x = torch.cat([self.u, self.i])
        layers = [x]
        for _ in range(2 if self.freedom else 3):
            layers.append(torch.sparse.mm(adj, layers[-1]))
        u, i = torch.stack(layers).mean(0).split(self.shape)
        if self.freedom:
            i = i + torch.sparse.mm(self.content, self.i)
        return u, i

    def ranking_loss(self, users, pos, neg):
        u, i = self()
        gap = (u[users] * (i[pos] - i[neg])).sum(1)
        loss = F.softplus(-gap).mean()
        if not self.freedom:
            norm = self.u[users].square() + self.i[pos].square() + self.i[neg].square()
            loss += 0.00005 * norm.sum(1).mean()
        return loss


def create(kind, train, features):
    if kind == "mgcl":
        return pilot.Pilot(train.shape, features, pilot.graph_tensor(train), 64).cuda()
    return GraphCF(train, features, kind == "freedom").cuda()


@torch.no_grad()
def factors(model):
    model.eval()
    if isinstance(model, GraphCF):
        return model()
    _, views = model.encode()
    users = torch.cat([u * s for (u, _), s in zip(views, (1.0, 0.4, 1.0))], dim=1)
    items = torch.cat([i for _, i in views], dim=1)
    return users, items


@torch.no_grad()
def top_items(users, items, train, k=100):
    ranks, values = [], []
    for start in range(0, len(users), 512):
        block = slice(start, start + 512)
        scores = users[block] @ items.T
        seen = train[block].tocoo()
        scores[seen.row, seen.col] = -torch.inf
        v, idx = scores.topk(k, dim=1)
        ranks.append(idx)
        values.append(v)
    return torch.cat(ranks).cpu().numpy(), torch.cat(values).cpu().numpy()
