"""Rebuild the stage scores using only Python and public, grouped hit counts."""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from agent.demo import verify

E = Path(__file__).resolve().parent / "evidence"


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, tag):
    if not ok:
        raise ValueError(tag)


def rankings():
    ref = {(r["dataset"], r["method"]): r for r in rows(E / "06_main.csv")}
    counts = {r["dataset"]: int(r["users"]) for r in rows(E / "01_data.csv")}
    by_run = defaultdict(list)
    for row in rows(E / "rank_counts.csv"):
        by_run[row["dataset"], row["method"], row["seed"]].append(row)
    discount = [1 / math.log2(j + 2) for j in range(20)]
    expected = {
        (d, m, str(s))
        for d in counts
        for m in ("mgcl+pair", "trust+trust", "adapt_hard+adaptive")
        for s in (42, 43, 44)
    }
    check(set(by_run) == expected and len(expected) == 27, "missing run")
    means = defaultdict(list)
    for (ds, m, s), groups in by_run.items():
        ndcg = recall = n = 0
        for r in groups:
            k, u = int(r["targets"]), int(r["users"])
            hits = [int(r["hit" + str(j)]) for j in range(1, 21)]
            check(
                k > 0
                and u > 0
                and min(hits) >= 0
                and max(hits) <= u
                and sum(hits) <= u * k,
                "invalid group",
            )
            ndcg += sum(a * b for a, b in zip(hits, discount)) / sum(discount[:k])
            recall += sum(hits) / k
            n += u
        check(n == counts[ds], ds)
        for key, v in [("ndcg", ndcg / n), ("recall", recall / n)]:
            check(abs(float(ref[ds, m][key + s]) - v) < 1e-10, (ds, m, s, key))
            means[ds, m, key].append(v)
    for (ds, m, key), values in sorted(means.items()):
        check(
            abs(float(ref[ds, m][key + "20"]) - statistics.mean(values)) < 1e-10,
            (ds, m, key),
        )
        check(
            abs(float(ref[ds, m]["sd_" + key]) - statistics.stdev(values)) < 1e-10,
            "std",
        )
        if key == "ndcg":
            print(ds, m, "NDCG@20", round(statistics.mean(values), 6))
    training = rows(E / "training.csv")
    check(
        len(training) == 132 and sum(int(r["epochs"]) for r in training) == 17640,
        "ledger",
    )
    print("PASS: 27 rankings, two metrics, means, SDs and training ledger")


def agent(path, group=""):
    print("Graph QA", group or "A")
    labels = json.loads((E / ("labels" + group + ".json")).read_text())
    motifs = {
        g["id"]: g for g in json.loads((E / ("motifs" + group + ".json")).read_text())
    }
    trace = rows(path)
    check(
        len(trace) == len(labels) == (72 if group else 36)
        and {r["id"] for r in trace} == set(labels) == set(motifs),
        "query IDs",
    )
    correct = defaultdict(int)
    for r in trace:
        q = r["id"]
        tool, truth = labels[q]
        check(verify(motifs[q], tool) == truth, q)
        check(str(verify(motifs[q], r["tool"])) == r["verified"], q)
        correct["tool"] += r["tool"] == tool
        for key in (
            ["zero", "few", "verified"] if group else ["raw", "routed", "verified"]
        ):
            check(r[key] in ("True", "False"), q)
            correct[key] += r[key] == str(truth)
        correct["strict"] += r["tool"] == tool and r["verified"] == str(truth)
    print("Correct out of", len(trace), dict(correct))
    for k in [
        "route_input",
        "route_output",
        "graph_input",
        "zero_input" if group else "raw_input",
    ]:
        print(k, sum(int(r[k]) for r in trace))
    print("Median agent ms", statistics.median(float(r["agent_ms"]) for r in trace))


if __name__ == "__main__":
    rankings()
    agent(Path(sys.argv[1]) if len(sys.argv) > 1 else E / "agent.csv")
    agent(Path(sys.argv[2]) if len(sys.argv) > 2 else E / "agent_b.csv", "_b")
