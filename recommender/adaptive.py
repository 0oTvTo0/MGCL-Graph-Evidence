"""Cross-check each directed recommendation using the observed graph alone.
No clean graph, raw metadata or target labels are passed to repair().
"""

from core import (
    ROOT,
    Guided,
    Path,
    digest,
    evidence,
    guard,
    normalize,
    np,
    pilot,
    read,
    sp,
    sparse,
)


def clip_top(g, k=20):
    x = g.tocsr()
    x.eliminate_zeros()
    counts = np.diff(x.indptr)
    if counts.max() <= k:
        return x
    # Partition each nonempty row using descending weights, item ID as tie breaker.
    rows = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    order = np.lexsort((x.indices, -x.data, rows))
    keep = order[(np.arange(len(rows)) - np.repeat(x.indptr[:-1], counts)) < k]
    return sp.csr_matrix(
        (x.data[keep], (rows[keep], x.indices[keep])), shape=g.shape, dtype=np.float32
    )


def proof(graphs):
    flags = [g.sign().tocsr() for g in graphs]
    supports = []
    for x in flags:
        b = (x + x.T).sign().tocsr()
        supports.append(b)
    total = sum(supports)
    views = []
    for graph, binary, related in zip(graphs, flags, supports):
        guard()
        # Links with common neighbors survive some missing reciprocal evidence.
        both = binary.multiply(binary.T)
        overlap = related.multiply((total - related).sign())
        common = (binary @ binary.T).multiply(related).tocsr()
        # 1 shared neighbor gives partial support; 4 distinct witnesses saturate.
        common.data = np.minimum(common.data * 0.25, 1.0)
        # Independent checks combine as an OR, ensuring bounded confidence.
        conf = related - (related - 0.85 * both).multiply(
            related - 0.9 * overlap
        ).multiply(related - common)
        conf = conf.tocsr()
        conf.eliminate_zeros()
        quality = np.asarray(graph.multiply(conf).sum(1)).ravel().clip(0, 1)
        views.append((graph, conf, quality))
    return views


def repair(views, degree, prior, mode="full"):
    """Restore some missing outgoing links from verified incoming ones.
    Channel reliability = the fraction of the item's edge mass supported by witnesses.
    """
    links = []
    source_weights = []
    for index, (g, confidence, quality) in enumerate(views):
        if mode == "fixed":
            channel = np.ones_like(quality)
        else:
            channel = 0.2 + 0.8 * quality
        # Sparse purchase history lowers reliance on co-interaction evidence.
        if index == 0 and mode != "fixed":
            channel *= 0.55 + 0.45 * degree / (degree + 5)
        raw = g
        if mode not in ("oneway", "unfiltered"):
            # If a reciprocal link is already present no extra vote is needed.
            incoming = g.T.tocsr()
            missing = incoming - incoming.multiply(g.sign())
            raw = raw + sp.diags(0.15 + 0.7 * (1 - quality)) @ missing
        if mode != "unfiltered":
            raw = 0.035 * raw + 0.965 * raw.multiply(confidence)
        dist = normalize(clip_top(raw))
        weights = prior[index] * channel
        source_weights.append(weights * (np.diff(dist.indptr) > 0))
        links.append(sp.diags(weights) @ dist)
    g = normalize(sum(links)).astype(np.float32)
    g.eliminate_zeros()
    w = np.column_stack(source_weights)
    w = w / np.maximum(1e-9, w.sum(1, keepdims=True))
    assert np.isfinite(g.data).all() and g.data.min() >= 0 and not g.diagonal().any()
    return g, w


def policy(ds):
    obj = read(ROOT / "policy" / ds / "lock.json")
    assert obj["algorithm_sha"] == digest(Path(__file__))
    return obj


def adaptive(ds, graphs, degree, mode="full"):
    return repair(proof(graphs), degree, policy(ds)["prior"], mode)


def adapt_model(ds, kind, train, feats, alpha, branch, noise):
    g, _ = adaptive(ds, *evidence(ds, noise))
    net = Guided(train.shape, feats, pilot.graph_tensor(train), 64).cuda()
    net.attach(sparse(g), alpha, branch)
    return net
