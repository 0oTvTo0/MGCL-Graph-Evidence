"""Read-only graph QA on the published motifs or custom graph queries."""

import argparse
import csv
import json
import os
import time
import urllib.request
from pathlib import Path

E = Path(__file__).resolve().parents[1] / "evidence"
DESCRIPTIONS = {
    "mutual": "Does any single layer have BOTH A->B and B->A?",
    "overlap": "Are at least two different layers linked in ANY direction?",
    "common": "Do A and B share any third outgoing neighbor in the co-interaction layer?",
}
MODEL = "qwen3:0.6b"


def route(question, port):
    schema = {
        "type": "object",
        "properties": {"tool": {"type": "string", "enum": list(DESCRIPTIONS)}},
        "required": ["tool"],
        "additionalProperties": False,
    }
    prompt = (
        """Select a graph tool. Return only JSON.
mutual = reciprocal, two-way, both directions, same layer.
overlap = multiple layers, two different layers, direction irrelevant.
common = common successor, outgoing lists intersect, share a third neighbor.
Example: Do they link to each other in one layer? {"tool":"mutual"}
Example: Do several layers show the link? {"tool":"overlap"}
Example: Do they have a shared neighbor? {"tool":"common"}
Question: """
        + question
    )
    data = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "format": schema,
        "stream": False,
        "think": False,
        "options": {"num_ctx": 1024, "temperature": 0, "seed": 42, "num_predict": 32},
    }
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(
        f"http://127.0.0.1:{int(port)}/api/chat", json.dumps(data).encode(), timeout=90
    ) as f:
        obj = json.load(f)
    tool = json.loads(obj["message"]["content"])["tool"]
    if tool not in DESCRIPTIONS:
        raise ValueError("Unknown graph operation")
    return (
        tool,
        obj["prompt_eval_count"],
        obj["eval_count"],
        obj["total_duration"] / 1e6,
    )


def retrieve(graph, tool):
    """Project an anonymous pair onto the requested layer or direction."""
    arcs = graph["arcs"]
    if len(arcs) != 3 or any(len(a) != 2 or set(a) - {0, 1} for a in arcs):
        raise ValueError("Expected three pairs of binary indicators")
    if tool == "mutual":
        return "Directed links (A to B, B to A) by layer: " + str(arcs)
    if tool == "overlap":
        return "Layers with an edge in either direction: " + str(
            [i + 1 for i, a in enumerate(arcs) if any(a)]
        )
    if tool == "common":
        return "Intersection of co-interaction successor lists: " + str(
            sorted(set(graph["left"]) & set(graph["right"]))
        )
    raise ValueError(tool)


def verify(graph, tool):
    if tool == "mutual":
        return any(x and y for x, y in graph["arcs"])
    if tool == "overlap":
        return sum(bool(x or y) for x, y in graph["arcs"]) >= 2
    if tool == "common":
        return not set(graph["left"]).isdisjoint(graph["right"])
    raise ValueError(tool)


class GraphReader:
    """Score the single tokens Yes and No with a frozen graph-reasoning LM."""

    def __init__(self, path):
        os.environ["USE_TF"] = "0"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.bfloat16,
            )
            .eval()
            .to("cuda")
        )
        self.ids = [self.tok.encode(x, add_special_tokens=False) for x in ("No", "Yes")]
        if any(len(x) != 1 for x in self.ids):
            raise ValueError("Expected one token per answer")

    def score(self, question, context):
        prompt = (
            "Use the graph evidence. Answer only Yes or No.\n"
            + context
            + "\nQuestion: "
            + question
        )
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        tok = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        with self.torch.inference_mode():
            start = time.perf_counter()
            logits = self.net(**tok, use_cache=False, logits_to_keep=1).logits[
                0, -1, [x[0] for x in self.ids]
            ]
            pred = bool(logits.argmax().item())
        return pred, tok.input_ids.shape[1], (time.perf_counter() - start) * 1000


def run(graph, reader, port):
    start = time.perf_counter()
    query = graph["question"]
    tool, prompt, generated, route_ms = route(query, port)
    info = retrieve(graph, tool)
    pred, n, ms = reader.score(DESCRIPTIONS[tool], info)
    exact = verify(graph, tool)
    elapsed = (time.perf_counter() - start) * 1000
    raw = (
        "Each layer lists A->B and B->A as bits. Layers: "
        + str(graph["arcs"])
        + "\nCo-interaction successors excluding A,B: A="
        + str(graph["left"])
        + " B="
        + str(graph["right"])
    )
    direct, n0, ms0 = reader.score(query, raw)
    return dict(
        id=graph["id"],
        tool=tool,
        evidence=info,
        raw=direct,
        routed=pred,
        verified=exact,
        overridden=pred != exact,
        route_input=prompt,
        route_output=generated,
        route_ms=round(route_ms, 3),
        graph_input=n,
        graph_ms=round(ms, 3),
        raw_input=n0,
        raw_ms=round(ms0, 3),
        agent_ms=round(elapsed, 3),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--motifs", type=Path, default=E / "motifs.json")
    args = parser.parse_args()
    graphs = json.loads(args.motifs.read_text(encoding="utf8"))
    start = time.perf_counter()
    reader = GraphReader(args.model)
    print(
        "load_s",
        time.perf_counter() - start,
        "params",
        sum(p.numel() for p in reader.net.parameters()),
        flush=True,
    )
    with args.output.open("x", encoding="utf8", newline="") as f:
        for i, g in enumerate(graphs):
            row = run(g, reader, args.port)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row["id"], row["tool"], row["agent_ms"], flush=True)
    print("peak_allocated_MiB", reader.torch.cuda.max_memory_allocated() / 2**20)
