# MGCL Graph Evidence

A reproducible study of recommendation with noisy item links on Amazon Baby, Sports and Clothing. The ranking pipeline uses a local PyTorch implementation of MGCL. A separate, frozen language-model agent audits small graph queries after ranking. The agent cannot modify the recommender or access test labels.

## Check the evidence in under a minute

Run with Python 3.11+ from the repository root. No model downloads, GPU or third-party modules are required.

~~~bash
python verify.py
python -m unittest discover
~~~

The script reconstructs NDCG@20 and Recall@20 for **27 rankings** from [grouped hit counts](evidence/rank_counts.csv). Each row groups users by their number of relevant test items. To recover NDCG, sum hits at each rank discounted by 1/log2(rank + 1), divide by that group's ideal discounted gain, then divide the sum over groups by the user count. Recall uses the number of targets as its denominator. This checks seed scores, means, sample SDs, the training ledger and saved graph QA traces. It cannot reconstruct the original user lists or bootstrap samples.

## Ranking results

Mean test NDCG@20 across seeds 42, 43 and 44. The primary comparison is stage III vs II. The stage I recipe was later evaluated on Sports and Clothing too.

| Dataset | Local MGCL | I · fixed pair | II · fixed trust | III · adaptive + protected mining | III vs MGCL | III vs II | Holm p vs II |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baby | .04192 | .04623 | .04596 | .04617 | +10.13% | +0.46% | .620 |
| Sports | .04824 | .05446 | .05490 | .05589 | +15.88% | +1.80% | .00510 |
| Clothing | .03659 | .04315 | .04551 | .04656 | +27.24% | +2.32% | .0000811 |

Stage III Recall@20 changed by −1.45%, −0.80% and +3.19% relative to II. The Baby result did not establish a reliable ranking improvement. Under 40% random neighbor replacement, the relative NDCG losses fell from 3.41% to 2.19%, 5.73% to 3.09%, and 6.67% to 2.62%. The absolute degradation differences passed Holm correction on Sports and Clothing. Only Clothing passed for the harder within-view node permutation.

[Main results](evidence/06_main.csv) · [All ablations](evidence/06_all_variants.csv) · [Bootstrap intervals](evidence/06_paired.csv) · [Holm tests](evidence/06_holm.csv) · [Noise](evidence/07_noise.csv) · [Costs](evidence/05_cost_snapshot.csv) · [Reproduction notes](PROTOCOL.md)

## How the ranking pipeline works

1. Learn user and item representations from ID, visual and text views. Use the published split. Mask training interactions during full-catalog evaluation.
2. Construct three directed top-20 graphs from training co-interactions and precomputed text and image features. Check reciprocity, cross-view support and common outgoing neighbors. [Graph operations](recommender/adaptive.py) use observed edges only.
3. Weight each view by item-level evidence and a validation-selected prior. Add a residual message to item representations. [Protected mining](recommender/mining.py) filters likely false negatives from high-scoring training candidates.
4. Combine the model's top 100 and graph retrieval's top 100 with reciprocal rank weights 1 and 0.5, offset 20. Report the top 20.

Holding the trained model fixed, switching from fixed to item-specific view weights changed NDCG by −0.63%, −0.25% and +0.54%. Multiple mechanisms contribute to the total gain. The complete recipe was kept consistent across all three datasets.

## Optional local graph audit

[Qwen3 0.6B](https://ollama.com/library/qwen3:0.6b) routes a question to one of three read-only operations. [Graph-R1-1.5B](https://huggingface.co/HKUST-DSAIL/Graph-R1-1.5B) scores two answer tokens. The selected operation also computes an exact answer. An incorrect route can survive verification. No user IDs, reviews, product IDs, training histories or weights are included. The anonymous local graph patterns are relabelled independently per question.

On 72 follow-up questions, Graph-R1 with two examples answered 39 correctly. Tool verification produced 70 correct answers. Requiring both a correct route and a correct answer gives 66/72. The deterministic graph operations account for most of the performance. The language model alone exhibited a strong No bias.

[Agent experiment](agent/README.md) · [Original traces](evidence/agent.csv) · [Follow-up traces](evidence/agent_b.csv)

## Compute and workload

The four workload dimensions are summarized below for context; the underlying records are in [the cost snapshot](evidence/05_cost_snapshot.csv), [training ledger](evidence/training.csv), [offline timings](evidence/08_latency.csv) and [agent traces](agent/README.md).

- **Model scale.** Trainable parameters of the complete recommender were 4,471,360 (Baby), 8,296,384 (Sports) and 9,323,136 (Clothing). The separate read-only graph audit used a local Qwen3-0.6B router (Q4_K_M, roughly 752M runtime parameters) and a frozen Graph-R1-1.5B reader (1,543,714,304 parameters, bfloat16, one forward pass over two answer tokens).
- **GPU compute.** One RTX 4060 Laptop GPU (8 GiB). The historical ranking ledger comprises 132 training runs and 17,640 epochs; sampled covered intervals amount to about 15.47 hours and an estimated 1.043 kWh of board energy, including concurrent board activity and excluding three unsampled gaps. No cloud inference fees.
- **Language-model tokens.** The two diagnostic audit rounds (108 questions total) used 35,444 tokens across the main path and comparison calls, with about 0.595 Wh of separately metered board energy. The language models did not contribute to recommendation scores.
- **Compute and inference efficiency.** Offline full-catalog timings per dataset (Baby / Sports / Clothing): model top-100 0.0404 / 0.1335 / 0.1748 s, graph retrieval 0.609 / 2.335 / 3.949 s, list fusion 0.0487 / 0.1421 / 0.1757 s; these have different boundaries and are not online per-query latency. Median local agent latency was 261 / 259 ms for rounds A / B. From the frozen top-100 lists, all 5,665,800 final rank positions matched on recomputation, and the 27 saved rankings reproduced within 1e-15.

## Scope and sources

The ranking study used one RTX 4060 Laptop GPU. The repository includes the three-seed ranking path and selected historical aggregates. A full independent retraining of the cleaned release is still unverified. No state-of-the-art claim is made. Prior versions used the same test splits.

- [MGCL](https://github.com/kangliu1225/MGCL) provided the architecture. This implementation uses normalized inputs, symmetric matched contrastive terms and full-catalog ranking.
- [FREEDOM](https://github.com/enoche/FREEDOM) provides links to processed features and fixed splits. [MMRec](https://github.com/enoche/MMRec) informed the FREEDOM comparison. Our local configuration sets its auxiliary loss to zero. [LightGCN](https://arxiv.org/abs/2002.02126) is the collaborative comparison.
- [MM-GF](https://arxiv.org/abs/2503.04406) is a local deterministic adaptation with a six-setting validation grid. Comparisons to this model are separate from three-seed pairs.
- Original Amazon review sources are listed in [data provenance](evidence/01_data.csv). Only aggregate audit statistics are included. Precomputed features were supplied by the dataset maintainers.

Obtain data and model files separately under their respective terms. No upstream repositories or pretrained weights are bundled. This snapshot is published for inspection and academic reproducibility. No blanket redistribution license is granted here.
