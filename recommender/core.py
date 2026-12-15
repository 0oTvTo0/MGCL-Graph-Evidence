# ruff: noqa: E402
# Configure local caches before importing scientific libraries.
"""Stage III. All paths and caches local. Train-only graph construction."""

import hashlib
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts"
ROOT.mkdir(exist_ok=True)
for key, folder in [
    ("TEMP", "tmp"),
    ("TMP", "tmp"),
    ("CUDA_CACHE_PATH", "cache/cuda"),
    ("TORCH_HOME", "cache/torch"),
    ("TORCHINDUCTOR_CACHE_DIR", "cache/inductor"),
]:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(ROOT / folder)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "3"

import mgcl as pilot
import numpy as np
import psutil
import scipy.sparse as sp
import torch
import torch.nn.functional as F

import models

torch.set_num_threads(3)
RUN = ROOT / "runs"
RUN.mkdir(exist_ok=True)
SETS = ("baby", "sports", "clothing")
SHAPES = {"baby": (19445, 7050), "sports": (35598, 18357), "clothing": (39387, 23033)}
COUNTS = {
    "baby": [118551, 20559, 21682],
    "sports": [218409, 37899, 40029],
    "clothing": [197338, 40150, 41189],
}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write(p, save):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    with tmp.open("wb") as f:
        save(f)
        f.flush()
        os.fsync(f.fileno())
    for k in range(40):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if k == 39:
                raise
            time.sleep(0.25)


def save(p, obj):
    write(
        p,
        lambda f: f.write(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode()
        ),
    )


def arrays(p, **data):
    write(p, lambda f: np.savez(f, **data))


def guard():
    while True:
        power = psutil.sensors_battery()
        if (
            (ROOT / "STOP").exists()
            or shutil.disk_usage(ROOT).free < 15 * 2**30
            or (power and not power.power_plugged)
        ):
            raise InterruptedError("STOP, disk reserve or battery")
        if not (ROOT / "COOL").exists():
            return
        time.sleep(3)


def source(ds):
    return PROJECT / "data" / ds


def validate_files(ds):
    info = read(PROJECT / "evidence" / "inputs.json")[ds]
    for k, v in info.items():
        if digest(source(ds) / k) != v:
            raise ValueError(f"Unexpected input {ds}/{k}")
    return info


def interactions(ds):
    mat = np.loadtxt(
        source(ds) / (ds + ".inter"), dtype=np.int32, skiprows=1, usecols=(0, 1, 4)
    )
    u, i, labels = mat.T
    assert (u.min(), i.min()) == (0, 0) and (u.max() + 1, i.max() + 1) == SHAPES[ds]
    assert np.bincount(labels).tolist() == COUNTS[ds]
    assert len(np.unique(u.astype(np.int64) * SHAPES[ds][1] + i)) == len(u)
    return mat


def split(ds, rows, k):
    u, i = rows[rows[:, 2] == k, :2].T
    x = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)), shape=SHAPES[ds])
    assert np.diff(x.indptr).min() > 0
    return x


def load(ds):
    guard()
    rows = interactions(ds)
    feats = []
    for name, dim in [("image", 4096), ("text", 384)]:
        arr = np.load(
            source(ds) / (name + "_feat.npy"), allow_pickle=False, mmap_mode="r"
        )
        assert arr.shape == (SHAPES[ds][1], dim)
        x = torch.tensor(arr, device="cuda", dtype=torch.float32)
        assert torch.isfinite(x).all()
        feats.append(F.normalize(x))
        del arr, x
    return split(ds, rows, 0), split(ds, rows, 1), feats


def make_graph(ds, train, feats):
    """Directed Top20 evidence. Keep sparsity even for the 23k-item set."""
    dest = RUN / ds / "edges.npz"
    if dest.exists():
        assert digest(dest) == read(dest.with_name("dataset.json"))["graph_sha"]
        return
    t = time.perf_counter()
    info = validate_files(ds)
    degree = np.asarray(train.sum(0)).ravel()
    norm = train @ sp.diags(np.maximum(1.0, degree) ** -0.5)
    co = (norm.T @ norm).tocsr()
    data = {"degree": degree}
    for k, view in enumerate(["co", "text", "image"]):
        indices, weights = [], []
        for start in range(0, len(degree), 384):
            guard()
            sl = slice(start, start + 384)
            if k == 0:
                s = torch.as_tensor(co[sl].toarray(), device="cuda")
            else:
                s = feats[2 - k][sl] @ feats[2 - k].T
            idx = torch.arange(len(s), device="cuda")
            s[idx, start + idx] = -torch.inf
            v, i = s.topk(20, dim=1)
            indices.append(i.cpu().numpy().astype(np.int32))
            weights.append(F.normalize(v.clamp_min(0), p=1, dim=1).cpu().numpy())
        data[view + "_ids"] = np.vstack(indices)
        data[view + "_weights"] = np.vstack(weights)
    arrays(dest, **data)
    save(
        dest.with_name("dataset.json"),
        dict(
            dataset=ds,
            shape=train.shape,
            counts=COUNTS[ds],
            user_min=int(np.diff(train.indptr).min()),
            user_median=float(np.median(np.diff(train.indptr))),
            degree_zero=int((degree == 0).sum()),
            feature_width=[4096, 384],
            files=info,
            data_bytes=sum((source(ds) / n).stat().st_size for n in info),
            graph_sha=digest(dest),
            prepare_s=time.perf_counter() - t,
            source="https://github.com/enoche/FREEDOM",
            timestamp=now(),
        ),
    )


def normalize(g):
    s = np.asarray(g.sum(1)).ravel()
    return (sp.diags(1 / np.maximum(s, 1e-10)) @ g).tocsr()


def evidence(ds, noise=0, seed=711):
    """Replace endpoints with distinct non-neighbors. Only noisy graphs used for agreement."""
    rng = np.random.default_rng(seed)
    graphs = []
    with np.load(RUN / ds / "edges.npz") as data:
        degree = data["degree"]
        for view in ["co", "text", "image"]:
            ids = data[view + "_ids"]
            w = data[view + "_weights"]
            n = len(w)
            if noise:
                # Each row is assigned a fixed ordering, nested across noise levels.
                rank = rng.random(ids.shape).argsort(1).argsort(1)
                replacements = rng.integers(n, size=ids.shape, dtype=np.int32)
                for col in range(20):
                    while True:
                        x = replacements[:, col]
                        bad = (
                            (x == np.arange(n))
                            | (ids == x[:, None]).any(1)
                            | (replacements[:, :col] == x[:, None]).any(1)
                        )
                        if not bad.any():
                            break
                        replacements[bad, col] = rng.integers(
                            n, size=bad.sum(), dtype=np.int32
                        )
                ids = np.where(rank < round(noise * 20), replacements, ids)
            g = sp.csr_matrix(
                (w.ravel(), (np.repeat(np.arange(n), 20), ids.ravel())), shape=(n, n)
            )
            g.eliminate_zeros()
            assert g.diagonal().max() == 0
            graphs.append(g)
    return graphs, degree


def assemble(graphs, degree, mode):
    c, t, v = graphs
    if mode == "pair":
        return (c + t) * 0.5
    if mode == "plain":
        return (c + t + v) * (1 / 3)
    if mode == "text":
        return t
    if mode == "co":
        return c
    if mode == "visual":
        return v
    # A neighbor earns trust if it returns the link or another graph supports it.
    # Downweight unsupported image-only links; scarce interactions increase reliance on text.
    binary = [a.sign() for a in graphs]
    total = sum(binary)
    confidence = degree / (degree + 8.0)
    weights = [
        0.4 + 0.6 * confidence,
        1.1 - 0.3 * confidence,
        np.full_like(degree, 0.35),
    ]
    agg = 0
    for index, (g, b, prior) in enumerate(zip(graphs, binary, weights)):
        if mode == "no_image" and index == 2:
            continue
        mutual = b.multiply(b.T)
        match = b.multiply((total - b).sign())
        if mode == "no_reciprocal":
            mutual = 0 * mutual
        if mode == "no_agree":
            match = 0 * match
        if mode == "equal_prior":
            prior = np.ones_like(degree)
        confidence_edge = 0.16 * b + 0.34 * mutual + 0.50 * match
        if mode == "prior_only":
            confidence_edge = b
        agg = agg + sp.diags(prior) @ g.multiply(confidence_edge)
    return normalize(agg)


def sparse(g):
    a = g.tocoo()
    return torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack((a.row, a.col)), device="cuda", dtype=torch.long),
        torch.as_tensor(a.data, dtype=torch.float32, device="cuda"),
        a.shape,
    ).coalesce()


class Guided(pilot.Pilot):
    """Item-side residual, shared ID branch. The neighbor embeddings receive BPR gradients."""

    def attach(self, graph, scale, kind):
        self.links = graph
        self.scale = scale
        self.kind = kind

    def encode(self):
        raw, out = super().encode()
        u, i = out[0]
        # Both endpoints and the main user embedding learn from the propagated residual.
        message = torch.sparse.mm(self.links, self.item if self.kind == "raw" else i)
        out[0] = (u, i + self.scale * message)
        return raw, out


def build(ds, kind, train, feats, alpha=0.8, branch="raw", noise=0, noise_seed=711):
    if kind in ("mgcl", "lightgcn", "freedom"):
        return models.create(kind, train, feats)
    g = assemble(*evidence(ds, noise, noise_seed), kind)
    net = Guided(train.shape, feats, pilot.graph_tensor(train), 64).cuda()
    net.attach(sparse(g), alpha, branch)
    return net
