"""MM-GF local protocol adaptation, based on Roh et al. arXiv:2503.04406v3 eqs. (7)-(16).
Use sparse products & extremal eigsh. Shift terms for modalities vanish on masked history.
Top-20 binary includes self, reconstructed from the cached cosine neighbors.
The five coefficients per dataset follow paper §5.1; tune alpha and s only on validation."""

from core import (
    ROOT,
    RUN,
    Path,
    arrays,
    digest,
    guard,
    interactions,
    now,
    np,
    save,
    sp,
    split,
    time,
    torch,
)
from scipy.sparse.linalg import eigsh
from utils3 import stats, table

HP = {
    "baby": (-0.1, 1.1, -0.7, 0.1, 0.0),
    "sports": (1.5, 1.8, 0.7, 1.9, 0.5),
    "clothing": (-0.1, 0.7, 1.9, 0.5, 0.2),
}
GRID = [(0.5, 1.0), (0.6, 0.7), (0.7, 0.6), (0.7, 0.8), (0.8, 0.6), (0.6, 0.5)]


def power(x, alpha, s, content):
    r = np.asarray(x.sum(1)).ravel().clip(min=1)
    c = np.asarray(x.sum(0)).ravel().clip(min=1)
    y = sp.diags(r ** (-alpha)) @ x @ sp.diags(c ** (alpha - 1))
    z = (y @ y.T if content else y.T @ y).tocsr()
    z.eliminate_zeros()
    z.data **= s
    z.sort_indices()
    return z


def knn(ds, view):
    with np.load(RUN / ds / "edges.npz") as f:
        ids = f[view + "_ids"][:, :19]
    n = len(ids)
    ids = np.column_stack([np.arange(n), ids])
    return sp.csr_matrix(
        (
            np.ones(ids.size, dtype=np.float32),
            (np.repeat(np.arange(n), 20), ids.ravel()),
        ),
        shape=(n, n),
    )


def csr(m):
    return torch.sparse_csr_tensor(
        torch.as_tensor(m.indptr, device="cuda"),
        torch.as_tensor(m.indices, device="cuda"),
        torch.as_tensor(m.data, dtype=torch.float32, device="cuda"),
        size=m.shape,
        device="cuda",
    )


def scores(ds, train, alpha, s):
    a, b, c, beta, gamma = HP[ds]
    p = power(train, alpha, s, False)
    v = np.random.default_rng(199).normal(size=p.shape[0]).astype(np.float32)

    def eig(end):
        return float(
            eigsh(
                p,
                k=1,
                which=end,
                v0=v,
                tol=1e-5,
                maxiter=800,
                return_eigenvectors=False,
            )[0]
        )

    lo = 0.0 if s == 1 else min(0, eig("SA"))
    hi = eig("LA")
    # All three datasets have zero-degree items -> smallest eigenvalue is <=0.
    span = hi - lo
    assert span > 0
    h = (p - lo * sp.eye(p.shape[0], dtype=np.float32)).tocsr()
    pdev = csr(h)
    text = power(knn(ds, "text"), alpha, s, True)
    side = beta * text
    if gamma:
        side = side + gamma * power(knn(ds, "image"), alpha, s, True)
    # First order modality diagonal shifts only score training items, all of which are masked.
    top = []
    for start in range(0, train.shape[0], 256):
        if start % 1024 == 0:
            guard()
        rows = train[start : start + 256]
        x = torch.as_tensor((rows @ h).toarray(), device="cuda", dtype=torch.float32)
        x2 = torch.sparse.mm(pdev, x.T.contiguous()).T
        x3 = torch.sparse.mm(pdev, x2.T.contiguous()).T
        prediction = a * x + (b / span) * x2 + (c / (span * span)) * x3
        prediction += torch.as_tensor(
            (rows @ side).toarray(), device="cuda", dtype=torch.float32
        )
        u, i = rows.nonzero()
        prediction[u, i] = -torch.inf
        values, ids = prediction.topk(20, dim=1)
        assert torch.isfinite(values).all()
        top.append(ids.cpu().numpy().astype(np.int16))
    return np.vstack(top), lo, hi


def run(ds):
    out = ROOT / "mmgf" / ds
    if (out / "done.json").exists():
        return
    rows = interactions(ds)
    train = split(ds, rows, 0)
    valid = split(ds, rows, 1)
    torch.cuda.reset_peak_memory_stats()
    records = []
    for i, (alpha, s) in enumerate(GRID):
        guard()
        t = time.perf_counter()
        pred, lo, hi = scores(ds, train, alpha, s)
        n, r = stats(pred, valid, train).mean(0)
        records.append(
            dict(
                dataset=ds,
                idx=i,
                alpha=alpha,
                s=s,
                valid_n20=n,
                valid_r20=r,
                min_eig=lo,
                max_eig=hi,
                wall_s=time.perf_counter() - t,
            )
        )
        arrays(out / f"pred_{i}.npz", ids=pred)
        table(out / "validation.csv", records)
        print(now(), records[-1], flush=True)
    selected = max(records, key=lambda x: x["valid_n20"])
    save(
        out / "lock.json",
        dict(
            rule="max validation NDCG@20",
            time=now(),
            selected=selected,
            sha256=digest(Path(__file__)),
            from_paper=HP[ds],
            paper="https://arxiv.org/abs/2503.04406v3",
        ),
    )
    with np.load(out / f"pred_{selected['idx']}.npz") as f:
        best = f["ids"]
    values = stats(best, split(ds, rows, 2), train)
    arrays(out / "user_scores.npz", scores=values)
    n, r = values.mean(0)
    result = dict(
        dataset=ds,
        time=now(),
        ndcg20=n,
        recall20=r,
        grid_s=sum(row["wall_s"] for row in records),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        parameters=0,
        llm_tokens=0,
        cloud_cost_cny=0,
    )
    save(out / "done.json", result)
    print("complete", result)
