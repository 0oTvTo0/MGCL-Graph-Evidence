"""Separate diagnostic on new item pairs, with fixed few-shot prompts."""

import argparse
import csv
import json
import time
from pathlib import Path

from demo import DESCRIPTIONS, E, GraphReader, retrieve, route, verify

EXAMPLES = {
    "mutual": [
        ("Layer 1: A->B. Layer 2: B->A. Layer 3: none.", "No"),
        ("Layer 1: none. Layer 2: A->B, B->A. Layer 3: none.", "Yes"),
    ],
    "overlap": [("Connected layers: 1, 3.", "Yes"), ("Connected layers: 2.", "No")],
    "common": [("Shared successors: none.", "No"), ("Shared successors: 4, 9.", "Yes")],
}


def project(g, tool):
    def items(xs):
        return ", ".join(map(str, xs)) or "none"

    if tool == "mutual":
        return " ".join(
            f"Layer {k}: "
            + items([edge for edge, flag in zip(["A->B", "B->A"], a) if flag])
            + "."
            for k, a in enumerate(g["arcs"], 1)
        )
    if tool == "overlap":
        return (
            "Connected layers: "
            + items([i for i, a in enumerate(g["arcs"], 1) if any(a)])
            + "."
        )
    if tool == "common":
        return (
            "Shared successors: "
            + items(sorted(set(g["left"]) & set(g["right"])))
            + "."
        )
    raise ValueError(tool)


class FewShot(GraphReader):
    def decide(self, g, tool):
        info = project(g, tool)
        # Fixed demonstrations, unrelated to the archived products.
        prefix = "Answer Yes or No. " + DESCRIPTIONS[tool] + "\n"
        for x, y in EXAMPLES[tool]:
            prefix += x + "\nAnswer: " + y + "\n"
        prefix += info + "\nAnswer:"
        tok = self.tok(prefix, return_tensors="pt", add_special_tokens=False).to("cuda")
        choices = [
            self.tok.encode(" " + v, add_special_tokens=False) for v in ("No", "Yes")
        ]
        if any(len(v) != 1 for v in choices):
            raise ValueError(choices)
        with self.torch.inference_mode():
            t = time.perf_counter()
            logits = self.net(**tok, use_cache=False, logits_to_keep=1).logits[
                0, -1, [v[0] for v in choices]
            ]
            ans = bool(logits.argmax().item())
        return ans, tok.input_ids.shape[1], (time.perf_counter() - t) * 1000


def compare(g, reader, port):
    t = time.perf_counter()
    tool, inp, out, ms = route(g["question"], port)
    pred, n, dt = reader.decide(g, tool)
    exact = verify(g, tool)
    elapsed = (time.perf_counter() - t) * 1000
    zero, z, zm = reader.score(DESCRIPTIONS[tool], retrieve(g, tool))
    return dict(
        id=g["id"],
        tool=tool,
        evidence=project(g, tool),
        zero=zero,
        few=pred,
        verified=exact,
        overridden=pred != exact,
        route_input=inp,
        route_output=out,
        route_ms=round(ms, 3),
        graph_input=n,
        graph_ms=round(dt, 3),
        zero_input=z,
        zero_ms=round(zm, 3),
        agent_ms=round(elapsed, 3),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    graphs = json.loads((E / "motifs_b.json").read_text(encoding="utf8"))
    start = time.perf_counter()
    reader = FewShot(args.model)
    print("load_s", time.perf_counter() - start, flush=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        for i, g in enumerate(graphs):
            row = compare(g, reader, args.port)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row["id"], row["tool"], row["agent_ms"], flush=True)
    print("peak_allocated_MiB", reader.torch.cuda.max_memory_allocated() / 2**20)
