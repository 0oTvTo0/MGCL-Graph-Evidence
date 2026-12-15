"""Choose the three global evidence priors only on validation.
Training and local reliabilities stay separate from all held-out targets."""

from adaptive import proof, repair
from core import (
    ROOT,
    Path,
    arrays,
    assemble,
    digest,
    evidence,
    guard,
    interactions,
    now,
    np,
    save,
    split,
)
from utils3 import S3, candidate, fuse, rank, stats, table

OPTIONS = [[1, 1, 0.1], [1, 1, 0.5], [1, 1, 1], [2, 1, 0.25], [1, 2, 0.25], [1, 1, 2]]


def choose(ds):
    out = ROOT / "policy" / ds
    if (out / "lock.json").exists():
        return
    train, valid = [split(ds, interactions(ds), k) for k in (0, 1)]
    preds = [rank(ds, "mgcl", s) for s in S3]
    rows = []
    scores = []
    for p in (0, 30):
        graphs, deg = evidence(ds, p / 100, 1662)
        vv = proof(graphs)
        for k in ["pair", "trust", "plain", "co", "text", "visual"] + list(
            range(len(OPTIONS))
        ):
            guard()
            adaptive = isinstance(k, int)
            if adaptive:
                g, w = repair(vv, deg, OPTIONS[k])
            else:
                g = assemble(graphs, deg, k)
            near = candidate(train, g)
            m = np.array(
                [
                    stats(fuse(pred, near, train.shape[1]), valid, train).mean(0)
                    for pred in preds
                ]
            )
            n, r = m.mean(0)
            rows.append(
                dict(
                    dataset=ds,
                    noise=p,
                    mode=k,
                    prior=OPTIONS[k] if adaptive else None,
                    ndcg20=n,
                    recall20=r,
                )
            )
            print(ds, p, k, round(n, 6), round(r, 6))
    table(out / "validation.csv", rows)
    for j, prior in enumerate(OPTIONS):
        a, b = [r for r in rows if r["mode"] == j]
        scores.append(0.8 * a["ndcg20"] + 0.2 * b["ndcg20"])
    winner = int(np.argmax(scores))
    graphs, deg = evidence(ds)
    g, w = repair(proof(graphs), deg, OPTIONS[winner])
    arrays(out / "weights.npz", weights=w, degree=deg)
    save(
        out / "lock.json",
        dict(
            dataset=ds,
            selected=winner,
            prior=OPTIONS[winner],
            options=OPTIONS,
            score=scores,
            rule="80% clean / 20% random 30% rewiring validation NDCG@20, seed 1662, mgcl 42:44; graph only",
            training="residual 0.8, same supervised losses, RRF .5",
            time=now(),
            algorithm_sha=digest(Path(__file__).with_name("adaptive.py")),
            code=digest(Path(__file__)),
            weights_mean=w.mean(0).tolist(),
            weights_sd=w.std(0).tolist(),
        ),
    )
    print("locked", ds, OPTIONS[winner])
