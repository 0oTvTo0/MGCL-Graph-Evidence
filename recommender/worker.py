import sys

from core import (
    ROOT,
    RUN,
    Path,
    arrays,
    build,
    digest,
    guard,
    json,
    load,
    make_graph,
    models,
    now,
    np,
    pilot,
    read,
    save,
    time,
    torch,
    write,
)
from mining import new_model

BATCH = 2048


def status(folder, action, **fields):
    obj = dict(time=now(), job=folder.name, action=action, **fields)
    with (folder / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(obj) + "\n")
    save(ROOT / "live.json", obj)
    print(obj, flush=True)


def training(ds, name, cfg):
    folder = RUN / ds / name
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "done.json").exists():
        return
    guard()
    start = time.perf_counter()
    seed = cfg["seed"]
    kind = cfg["kind"]
    cap = cfg.get("epochs", 150)
    status(folder, "loading", dataset=ds, config=cfg)
    train, valid, feats = load(ds)
    make_graph(ds, train, feats)
    fingerprint = {
        p.name: digest(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("core.py"),
            Path(pilot.__file__),
            Path(models.__file__),
            RUN / ds / "edges.npz",
        ]
    }
    fingerprint["mining.py"] = digest(Path(__file__).with_name("mining.py"))
    if kind.startswith("adapt"):
        fingerprint["adaptive.py"] = digest(Path(__file__).with_name("adaptive.py"))
    metadata = dict(
        config=cfg,
        code=fingerprint,
        batch=BATCH,
        patience=6,
        eval_interval=5,
        optimizer="Adam .001 + MGCL contrast Adam .0001",
        selection="maximum validation NDCG@20",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=sys.version,
        numpy=np.__version__,
        dataset=ds,
    )
    if (folder / "protocol.json").exists():
        old = read(folder / "protocol.json")
        assert old["code"] == fingerprint and old["config"] == cfg, "protocol mismatch"
    save(folder / "protocol.json", metadata)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = (
        build(ds, kind, train, feats)
        if kind in ("mgcl", "lightgcn", "freedom", "trust")
        else new_model(
            ds,
            kind,
            train,
            feats,
            cfg.get("alpha", 0.8),
            cfg.get("branch", "raw"),
            cfg.get("noise", 0),
        )
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    mg = isinstance(net, pilot.Pilot)
    opts = [opt]
    if mg:
        contrast = torch.optim.Adam(net.parameters(), lr=0.0001)
        opts.append(contrast)
        w = torch.ones((train.shape[1], 2), device="cuda")
    best = -1.0
    best_ep = ep = 0
    hist = []
    last = folder / "resume.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(state["weights"])
        for optimizer, x in zip(opts, state["opts"]):
            optimizer.load_state_dict(x)
        torch.cuda.set_rng_state(state["cuda"])
        rng.bit_generator.state = state["rng"]
        hist = state["history"]
        ep = hist[-1]["epoch"]
        best, best_ep = max((r["n20"], -r["epoch"]) for r in hist if "n20" in r)
        best_ep = -best_ep
        write(folder / "best.pt", lambda f: torch.save(state["best"], f))
        del state
    nparams = sum(p.numel() for p in net.parameters() if p.requires_grad)
    status(folder, "start", dataset=ds, epoch=ep, params=nparams)
    while ep < cap and ep - best_ep < 30:
        guard()
        ep += 1
        net.train()
        if not mg:
            net.begin_epoch()
        logs = []
        t = time.perf_counter()
        for step, (u, i, j) in enumerate(pilot.batches(train, rng, BATCH)):
            if step % 12 == 0:
                guard()
            opt.zero_grad(set_to_none=True)
            loss = net.ranking_loss(u, i, j)
            loss.backward()
            opt.step()
            if mg:
                contrast.zero_grad(set_to_none=True)
                cl = net.contrast_loss(u, i, w)
                cl.backward()
                contrast.step()
            logs.append(
                torch.stack((loss.detach(), cl.detach() if mg else loss.detach() * 0))
            )
        a, b = torch.stack(logs).mean(0).tolist()
        if not np.isfinite(a + b):
            raise ValueError("nonfinite training")
        row = dict(
            epoch=ep, bpr=a, contrast=b, train_s=time.perf_counter() - t, time=now()
        )
        hist.append(row)
        if ep % 5 == 0:
            t = time.perf_counter()
            users, items = models.factors(net)
            ids, scores = models.top_items(users, items, train, 20)
            n, r = pilot.metrics_for(ids, valid).mean(0).tolist()
            assert np.isfinite(scores).all()
            row.update(n20=n, r20=r, validation_s=time.perf_counter() - t)
            if n > best:
                best, best_ep = n, ep
                write(folder / "best.pt", lambda f: torch.save(net.state_dict(), f))
            save(folder / "history.json", hist)
            status(
                folder,
                "validation",
                dataset=ds,
                **{k: v for k, v in row.items() if k != "time"},
                best_epoch=best_ep,
                best_valid=best,
            )
            if ep % 15 == 0:
                snapshot = dict(
                    weights=net.state_dict(),
                    opts=[x.state_dict() for x in opts],
                    cuda=torch.cuda.get_rng_state(),
                    rng=rng.bit_generator.state,
                    history=hist,
                    best=torch.load(
                        folder / "best.pt", weights_only=True, map_location="cpu"
                    ),
                )
                write(last, lambda f: torch.save(snapshot, f))
                del snapshot
    net.load_state_dict(
        torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    )
    users, items = models.factors(net)
    timing = []
    for repeat in range(3):
        guard()
        torch.cuda.synchronize()
        t = time.perf_counter()
        ids, scores = models.top_items(users, items, train, 100)
        timing.append(time.perf_counter() - t)
    assert ids.max() < 32767 and np.isfinite(scores).all()
    val = pilot.metrics_for(ids[:, :20], valid).mean(0).tolist()
    assert abs(val[0] - best) < 0.0002
    arrays(
        folder / "ranking.npz",
        ids=ids.astype(np.int16),
        scores=scores.astype(np.float32),
        epoch=best_ep,
    )
    done = dict(
        dataset=ds,
        name=name,
        **cfg,
        trained_epochs=ep,
        chosen_epoch=best_ep,
        valid_ndcg20=best,
        replay_ndcg=val[0],
        valid_recall20=val[1],
        train_s=sum(x["train_s"] for x in hist),
        validate_s=sum(x.get("validation_s", 0) for x in hist),
        params=nparams,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        inference_s=timing,
        final_process_s=time.perf_counter() - start,
        time=now(),
        sha=digest(folder / "best.pt"),
        rank_hash=digest(folder / "ranking.npz"),
        llm_tokens=0,
        cloud_cost_cny=0,
    )
    save(folder / "done.json", done)
    status(folder, "done", dataset=ds, selected=best_ep, ndcg=best)
