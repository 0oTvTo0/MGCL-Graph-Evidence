def new_model(ds, kind, train, feats, alpha, branch, noise):
    from types import MethodType

    from core import build, evidence, np, torch

    if kind in ("hard", "safe_hard"):
        net = build(ds, "trust", train, feats, alpha, branch, noise)
    else:
        from adaptive import adapt_model

        net = adapt_model(ds, kind, train, feats, alpha, branch, noise)
        if kind == "adapt":
            return net
    protected = kind in ("safe_hard", "adapt_hard")
    # Never draw another true training item as a negative. For the protected
    # variant, suppress additional hard negatives with reliable graph support.
    exclude = train.copy()
    if protected:
        edges, _ = evidence(ds)
        flags = [g.sign() for g in edges]
        overlap = sum(flags)
        overlap.data = (overlap.data >= 2).astype(np.float32)
        overlap.eliminate_zeros()
        reciprocal = flags[0].multiply(flags[0].T) + flags[1].multiply(flags[1].T)
        reliable = (overlap + reciprocal).sign()
        exclude = (exclude + train @ reliable).sign()
    net.excluded = torch.as_tensor(exclude.astype(bool).toarray(), device="cuda")
    net.seen_ratio = float(exclude.nnz / np.prod(train.shape))

    def rank(self, users, pos, neg):
        raw, views = self.encode()
        # Pair the same uniform candidates across both arms. Use hard mining
        # on one quarter of each BPR minibatch; ordinary negatives otherwise.
        with torch.no_grad():
            use = users[: len(users) // 4]
            choices = torch.randint(self.items, (len(use), 16), device=users.device)
            score = sum(
                w * (u[use, None, :] * i[choices]).sum(-1)
                for (u, i), w in zip(views, [1.0, 0.4, 1.0])
            )
            score.masked_fill_(self.excluded[use[:, None], choices], -torch.inf)
            best, idx = score.max(1)
            picked = choices.gather(1, idx[:, None]).squeeze(1)
            neg = neg.clone()
            neg[: len(use)] = torch.where(torch.isfinite(best), picked, neg[: len(use)])
        loss = 0.0
        for k, (u, i) in enumerate(views):
            gap = (u[users] * (i[pos] - i[neg])).sum(1)
            norm = (
                self.user[k, users].square()
                + raw[k][pos].square()
                + raw[k][neg].square()
            )
            loss = (
                loss
                + torch.nn.functional.softplus(-gap).mean()
                + (0.0005 if k == 0 else 0.00005) * norm.sum(1).mean()
            )
        return loss

    net.ranking_loss = MethodType(rank, net)
    return net
