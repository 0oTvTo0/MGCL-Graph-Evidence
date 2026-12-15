"""Frozen protocol. Preview uses validation only. Report clean and corrupted edges separately."""

import csv
import io

from core import ROOT, RUN, SHAPES, digest, guard, np, pilot, read, torch, write

S3 = (42, 43, 44)
D = ROOT / "results"


def folder(ds, name):
    p = RUN / ds / name
    if (p / "done.json").exists():
        return p
    raise FileNotFoundError(str(p))


def rank(ds, k, s):
    d = folder(ds, k + "_" + str(s))
    meta = read(d / "done.json")
    if "rank_hash" in meta:
        assert digest(d / "ranking.npz") == meta["rank_hash"]
    with np.load(d / "ranking.npz") as f:
        a = f["ids"].astype(np.int32)
    assert a.shape == (SHAPES[ds][0], 100) and a.min() >= 0 and a.max() < SHAPES[ds][1]
    return a


def table(p, rows):
    buf = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    wr = csv.DictWriter(buf, fieldnames=fields)
    wr.writeheader()
    wr.writerows(rows)
    write(p, lambda f: f.write(buf.getvalue().encode("utf-8-sig")))


def stats(pred, y, train):
    assert (
        pred.min() >= 0
        and pred.max() < train.shape[1]
        and pred.shape == (train.shape[0], 20)
    )
    assert (np.diff(np.sort(pred, axis=1), axis=1) > 0).all()
    assert not train[
        np.repeat(np.arange(len(pred)), 20), pred.flatten().astype(int)
    ].sum()
    return pilot.metrics_for(pred.astype(np.int32), y)


def candidate(train, g):
    a = (train @ g).tocsr()
    a -= a.multiply(train)
    a.eliminate_zeros()
    out = []
    for start in range(0, train.shape[0], 256):
        if start % 2048 == 0:
            guard()
        mat = torch.as_tensor(
            a[start : start + 256].toarray(), device="cuda", dtype=torch.float32
        )
        v, i = mat.topk(100, dim=1)
        out.append(i.masked_fill(v <= 0, -1).cpu().numpy().astype(np.int32))
    return np.concatenate(out)


def fuse(a, b, n, alpha=0.5):
    out = []
    points = torch.arange(21, 121, device="cuda", dtype=torch.float).reciprocal()
    for start in range(0, len(a), 512):
        if start % 2048 == 0:
            guard()
        x = torch.as_tensor(a[start : start + 512], dtype=torch.long, device="cuda")
        y = torch.as_tensor(b[start : start + 512], dtype=torch.long, device="cuda")
        grid = torch.zeros((len(x), n), device="cuda")
        grid.scatter_(1, x, points.expand_as(x))
        grid.scatter_add_(1, y.clamp_min(0), (y >= 0) * points * alpha)
        out.append(grid.topk(20, dim=1).indices.cpu().numpy().astype(np.int32))
    return np.vstack(out)


def overview(ds, mode, data, seeds):
    rows = []
    for name, score in data.items():
        x = np.asarray(score)
        seedmeans = x.mean(1)
        mean = seedmeans.mean(0)
        row = dict(
            dataset=ds,
            group=mode,
            method=name,
            n_seeds=len(x),
            ndcg20=mean[0],
            recall20=mean[1],
        )
        if len(x) > 1:
            row.update(
                sd_ndcg=seedmeans[:, 0].std(ddof=1),
                sd_recall=seedmeans[:, 1].std(ddof=1),
            )
        for s, (n, r) in zip(seeds, seedmeans):
            row.update({f"ndcg{s}": n, f"recall{s}": r})
        rows.append(row)
    return rows


def intervals(ds, data, pairs):
    """Resample users (not random seeds), averaging within-user first."""
    rng = np.random.default_rng(22026)
    diffs = []
    for key, ref in pairs:
        diffs.append((np.asarray(data[key]) - np.asarray(data[ref])).mean(0))
    matrix = np.column_stack(diffs)
    n = len(matrix)
    sims = []
    for _ in range(100):
        guard()
        ids = rng.integers(n, size=(50, n))
        counts = np.bincount(
            (ids + np.arange(50)[:, None] * n).ravel(), minlength=n * 50
        )
        sims.append(counts.reshape(50, n) @ matrix / n)
    lower, upper = np.quantile(np.vstack(sims), [0.025, 0.975], axis=0)
    rows = []
    for j, (name, ref) in enumerate(pairs):
        for k, metric in enumerate(("ndcg20", "recall20")):
            i = j * 2 + k
            change = matrix[:, i].mean()
            rows.append(
                dict(
                    dataset=ds,
                    method=name,
                    reference=ref,
                    metric=metric,
                    delta=change,
                    relative_pct=(
                        100 * change / np.asarray(data[ref])[:, :, k].mean()
                        if abs(np.asarray(data[ref])[:, :, k].mean()) > 1e-10
                        else None
                    ),
                    lo95=lower[i],
                    hi95=upper[i],
                    users=n,
                    draws=5000,
                    n_seeds=len(data[ref]),
                )
            )
    return rows


def attach(data, key, top, train, labels):
    data.setdefault(key, []).append(stats(top, labels, train))
