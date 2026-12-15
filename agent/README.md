# Local graph-question audit

The recommendation graph has three kinds of directed links. The audit asks whether a pair has a reciprocal connection in a single layer, support in at least two layers in either direction, or a common co-interaction successor. The model receives only A, B, three pairs of direction flags and independently relabelled local successor sets. No personal records, product names or split labels enter the question. Exact answers come from the observed graph, not human judgements of product relevance.

## Sample design

Each dataset contributes equally to each question family and to Yes/No answers. Sample A has 36 items with seed 20261215. Follow-up B has 72 items with seed 314156. B excludes the endpoints from A, avoids reusing endpoints within B and uses new question templates. The sets share graphs and may share neighboring nodes. B was designed after observing a negative-answer bias in A. Examples in the prompt were written by hand. The sampled questions are diagnostics, not an independent measure of recommendation quality or general graph reasoning.

## Model roles

1. A local [Qwen3 0.6B](https://ollama.com/library/qwen3:0.6b) instance chooses one of three tool names using a constrained JSON response, temperature zero, seed 42 and no thinking mode. The program accepts only these operations and only connects to loopback.
2. The tool projects the anonymous graph into a short evidence string. Frozen [Graph-R1-1.5B](https://huggingface.co/HKUST-DSAIL/Graph-R1-1.5B) scores Yes vs No with one forward pass. This measures single-token choice, with no long-form generation or fine-tuning. B changes examples, formatting and token prefix together. It does not isolate the causal effect of demonstrations.
3. A deterministic verifier checks the selected tool's predicate and overrides disagreement. Running the same tool directly would produce the same final answer. An incorrectly chosen tool can still produce a correct binary answer by coincidence. The strict endpoint requires both a correct route and a correct answer.

| Diagnostic | A (36) | B (72) |
|---|---:|---:|
| Raw graph, direct LM | 16 | — |
| Routed zero-shot LM | 18 | 36 |
| Routed two-example LM | — | 39 |
| Correct tool and verified answer | 33 | 66 |
| Verified answer only | 34 | 70 |
| Median local agent latency | 261 ms | 259 ms |

The routed zero-shot model always predicted No. The two-example version predicted Yes just three times. The strong final score comes from exact graph operations. The experiment did not establish an advantage over deterministic tools or a gain for the recommendation task.

## Local reproduction

Install a compatible CUDA PyTorch wheel first, then the dependencies in this folder. Use Ollama locally. The optional download script pins revision 9b1a619f0adba5734f64230dc2ff531f2ab5116d, checks upstream identity and file hashes, and does not load remote code. It expects this revision to still be the repository head. Review any upstream change manually. Inference uses local safetensors only. Commands below start from the project root. Choose unused output filenames.

~~~bash
python -m pip install -r agent/requirements.txt
ollama pull qwen3:0.6b
python agent/fetch_graph.py artifacts/Graph-R1
python agent/demo.py artifacts/Graph-R1 audit-a.csv
python agent/fewshot.py artifacts/Graph-R1 audit-b.csv
python verify.py audit-a.csv audit-b.csv
~~~

Ollama must be running on localhost (default port 11434). Specify a different port with `--port` if needed. The original routing model used Q4_K_M, digest 7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435, Ollama 0.40.0. Graph-R1 used bfloat16 and 1,543,714,304 parameters. Mutable Ollama tags, runtimes and hardware can change outputs. No credentials are needed for the saved-trace check.

| Resource | A | B |
|---|---:|---:|
| Router input / generated tokens | 4578 / 372 | 9192 / 750 |
| Reader tokens, main path / comparison | 2318 / 8381 | 5062 / 4791 |
| Observed peak device memory, MiB | 4078 | 4624 |
| Sampled board energy, Wh | 0.354 | 0.241 |
| Peak sampled temperature, °C | 40 | 36 |

Token totals include separate comparison calls. Reader tokens are inputs only. Agent latency includes routing, evidence retrieval, the main reader forward pass and verification. It excludes the comparison pass and initial Graph-R1 loading. Board energy uses the trapezoidal rule on power samples up to 15 seconds apart, including startup and concurrent GPU activity. No cloud inference fees.
