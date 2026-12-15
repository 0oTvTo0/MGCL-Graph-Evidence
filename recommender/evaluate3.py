"""Stage III final comparisons. Only the validation sweep in calibration.py can alter the priors."""

from adaptive import policy, proof, repair
from core import (
    Guided,
    arrays,
    assemble,
    digest,
    evidence,
    guard,
    interactions,
    load,
    models,
    now,
    np,
    pilot,
    save,
    sparse,
    split,
    time,
    torch,
)
from utils3 import (
    D,
    attach,
    candidate,
    folder,
    fuse,
    intervals,
    overview,
    rank,
    stats,
    table,
)

SEEDS = [42, 43, 44]
ARM = ["mgcl", "trust", "hard", "safe_hard", "adapt", "adapt_hard"]
FINAL = "adapt_hard+adaptive"
CONTROL = "trust+trust"
COMPARISONS = [
    (FINAL, CONTROL),
    (FINAL, "mgcl+pair"),
    (FINAL, "mgcl"),
    (FINAL, "trust+pair"),
    ("hard", "trust"),
    ("safe_hard", "hard"),
    ("adapt", "trust"),
    ("adapt_hard", "safe_hard"),
    ("adapt_hard", "adapt"),
    ("adapt_hard", "trust"),
    ("adapt_hard+pair", "trust+pair"),
    (FINAL, "adapt_hard+trust"),
    (FINAL, "adapt_hard+pair"),
    (FINAL, "adapt_hard+fixed"),
    (FINAL, "adapt_hard+oneway"),
    (FINAL, "adapt_hard+unfiltered"),
    ("mgcl+adaptive", "mgcl+trust"),
    ("mgcl+adaptive", "mgcl+pair"),
    (FINAL, "freedom"),
    (FINAL, "lightgcn"),
]


def ci(ds, data, pairs):
    return intervals(ds, data, pairs)


def graphpack(ds, gs, deg, extra):
    vv = proof(gs)
    prior = policy(ds)["prior"]
    acc = {"trust": assemble(gs, deg, "trust"), "pair": assemble(gs, deg, "pair")}
    for k in ["full", "fixed", "oneway", "unfiltered"] if extra else ["full"]:
        g, _ = repair(vv, deg, prior, k)
        acc["adaptive" if k == "full" else k] = g
    return acc


def clean(ds, op, train, labels, out):
    seeds = SEEDS if op == "main" else [42]
    buckets = {}
    gs, deg = evidence(ds)
    t = time.perf_counter()
    packed = graphpack(ds, gs, deg, True)
    graph_seconds = time.perf_counter() - t
    nearest = {}
    times = []
    for k, g in packed.items():
        t = time.perf_counter()
        nearest[k] = candidate(train, g)
        times.append(
            dict(
                dataset=ds, stage="candidate", method=k, seconds=time.perf_counter() - t
            )
        )
    for s in seeds:
        for k in ARM + ["freedom", "lightgcn"]:
            a = rank(ds, k, s)
            attach(buckets, k, a[:, :20], train, labels)
            options = (
                ["trust", "pair", "adaptive"]
                if k in ["mgcl", "trust", "adapt_hard"]
                else []
            )
            if k == "adapt_hard":
                options += ["fixed", "oneway", "unfiltered"]
            for g in options:
                t = time.perf_counter()
                pred = fuse(a, nearest[g], train.shape[1])
                times.append(
                    dict(
                        dataset=ds,
                        stage="rerank",
                        method=k + "+" + g,
                        seed=s,
                        seconds=time.perf_counter() - t,
                    )
                )
                attach(buckets, k + "+" + g, pred, train, labels)
                if op == "main" and k + "+" + g in [
                    FINAL,
                    CONTROL,
                    "mgcl+pair",
                    "adapt_hard+pair",
                ]:
                    arrays(out / f"list_{k}_{g}_{s}.npz", top=pred.astype(np.int16))
    table(out / (op + "_latency.csv"), times)
    table(out / (op + ".csv"), overview(ds, op, buckets, seeds))
    if op == "main":
        table(out / "paired.csv", ci(ds, buckets, COMPARISONS))
        arrays(out / "users.npz", **{k: np.stack(v) for k, v in buckets.items()})
        history = np.diff(train.indptr)
        groups = []
        for group, mask in [
            ("all", history > 0),
            ("1-4", history <= 4),
            ("5-9", (history >= 5) & (history <= 9)),
            ("10+", history >= 10),
        ]:
            for k in (
                "mgcl",
                "mgcl+pair",
                CONTROL,
                "trust",
                "safe_hard",
                "adapt_hard",
                FINAL,
            ):
                b = np.asarray(buckets[k])[:, mask]
                c = np.asarray(buckets[CONTROL])[:, mask]
                n, r = b.mean((0, 1))
                rec_new = ((b[:, :, 1] > 0) & (c[:, :, 1] == 0)).sum(1)
                rec_lost = ((b[:, :, 1] == 0) & (c[:, :, 1] > 0)).sum(1)
                groups.append(
                    dict(
                        dataset=ds,
                        history=group,
                        users=mask.sum(),
                        method=k,
                        ndcg20=n,
                        recall20=r,
                        mean_new_hits=rec_new.mean(),
                        mean_lost_hits=rec_lost.mean(),
                        reference=CONTROL,
                    )
                )
        table(out / "population.csv", groups)
    return dict(all_graphs_s=graph_seconds)


def shifted(graphs, seed):
    """A harder shift. Relabel 40% of nodes independently in each view.
    Local triangles and reciprocal links are preserved inside each affected view.
    """
    rng = np.random.default_rng(seed)
    damaged = []
    for g in graphs:
        ids = np.arange(g.shape[0])
        swap = rng.choice(len(ids), size=int(0.4 * len(ids)), replace=False)
        ids[swap] = np.roll(swap, 1)
        damaged.append(g[ids, :][:, ids].tocsr())
    return damaged


def replay_model(ds, key, s, train, features, graph):
    net = Guided(train.shape, features, pilot.graph_tensor(train), 64).cuda()
    path = folder(ds, f"{key}_{s}")
    net.load_state_dict(
        torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    )
    net.attach(sparse(graph), 0.8, "raw")
    u, i = models.factors(net)
    ids, _ = models.top_items(u, i, train, 100)
    return ids


def noise(ds, train, labels, out):
    _, _, features = load(ds)
    origin, deg = evidence(ds)
    oracle = sum(g.sign() for g in origin).sign()
    buckets = {}
    perseed = []
    preserved = []
    modes = [
        "mgcl+plain",
        "mgcl+trust",
        "mgcl+adaptive",
        "mgcl+oneway",
        "mgcl+fixed",
        CONTROL,
        FINAL,
    ]
    for s in SEEDS:
        clean = rank(ds, "mgcl", s)
        for pct in [0, 10, 20, 30, 40, "shift40"]:
            guard()
            gd = (
                shifted(origin, 2400 + s)
                if pct == "shift40"
                else evidence(ds, pct / 100, 711 + s - 42)[0]
            )
            actual = 1 - sum(
                a.sign().multiply(b.sign()).nnz for a, b in zip(origin, gd)
            ) / sum(g.nnz for g in origin)
            graph = graphpack(ds, gd, deg, True)
            graph["plain"] = assemble(gd, deg, "plain")
            # The clean graph is only used to compute this diagnostic AFTER reconstruction.
            for k in ("plain", "trust", "adaptive", "fixed", "oneway"):
                g = graph[k]
                kept = float(g.multiply(oracle).sum() / max(1, g.sum()))
                preserved.append(
                    dict(
                        dataset=ds,
                        seed=s,
                        noise=pct,
                        observed_changed=actual,
                        mode=k,
                        retained_mass=kept,
                    )
                )
                near = candidate(train, g)
                for base in ["mgcl"] + (
                    ["trust"]
                    if k == "trust"
                    else ["adapt_hard"]
                    if k == "adaptive"
                    else []
                ):
                    a = (
                        clean
                        if base == "mgcl"
                        else replay_model(ds, base, s, train, features, g)
                    )
                    tag = base + "+" + k
                    pred = fuse(a, near, train.shape[1])
                    z = stats(pred, labels, train)
                    buckets.setdefault(tag + "_" + str(pct), []).append(z)
                    n, r = z.mean(0)
                    perseed.append(
                        dict(
                            dataset=ds,
                            seed=s,
                            noise=pct,
                            method=tag,
                            ndcg20=n,
                            recall20=r,
                        )
                    )
            table(out / "noise_progress.csv", perseed)
    summary = []
    for k in modes:
        before = np.asarray(buckets[k + "_0"]).mean((0, 1))
        for pct in [0, 10, 20, 30, 40, "shift40"]:
            values = np.asarray(buckets[k + "_" + str(pct)])
            score = values.mean((0, 1))
            loss = 100 * (1 - score / before)
            summary.append(
                dict(
                    dataset=ds,
                    method=k,
                    noise=pct,
                    ndcg20=score[0],
                    recall20=score[1],
                    ndcg_loss_pct=loss[0],
                    recall_loss_pct=loss[1],
                )
            )
    pairs = []
    for noise in ["40", "shift40"]:
        for k in modes:
            buckets[k + "_change_" + noise] = np.asarray(
                buckets[k + "_" + noise]
            ) - np.asarray(buckets[k + "_0"])
        for a, b in [
            (FINAL, CONTROL),
            ("mgcl+adaptive", "mgcl+trust"),
            ("mgcl+adaptive", "mgcl+plain"),
            ("mgcl+adaptive", "mgcl+oneway"),
            ("mgcl+adaptive", "mgcl+fixed"),
        ]:
            pairs.append((a + "_change_" + noise, b + "_change_" + noise))
    result = ci(ds, buckets, pairs)
    for line in result:
        line.pop("relative_pct")
    table(out / "noise_paired.csv", result)
    table(out / "edge_quality.csv", preserved)
    table(out / "noise.csv", summary)
    arrays(out / "noise_users.npz", **{k: np.stack(v) for k, v in buckets.items()})
    return dict(realizations=len(SEEDS))


def run(ds, op):
    guard()
    out = D / ds
    out.mkdir(exist_ok=True, parents=True)
    assert op in ["preview", "main", "noise"]
    print(now(), ds, op, policy(ds)["prior"], flush=True)
    rows = interactions(ds)
    train = split(ds, rows, 0)
    labels = split(ds, rows, 1 if op == "preview" else 2)
    t = time.perf_counter()
    result = (
        noise(ds, train, labels, out)
        if op == "noise"
        else clean(ds, op, train, labels, out)
    )
    save(
        out / (op + ".ok"),
        dict(
            time=now(),
            seconds=time.perf_counter() - t,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            sha=digest(out / (op + ".csv")),
            **result,
        ),
    )
    print(now(), "completed", op, ds, flush=True)
