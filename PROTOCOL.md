# Reproducing the ranking path

## Frozen evidence vs a new fit

The default `python verify.py` uses grouped ranking counts. For a local audit beyond those counts, the cleaned graph and ranking code was run against the original frozen predictions, inputs and edge archives. The adaptive source weights matched within tolerance and **all 5,665,800 final rank positions** matched for three datasets and three seeds. A second check reconstructed the reported metrics from 27 saved top-20 lists and held-out items. The maximum absolute discrepancy was below 1e-15. These private inputs are intentionally excluded. The public script verifies the aggregates independently. No new optimizer runs were performed during release preparation.

## Data and environment

Use Python 3.13.7 with a compatible CUDA PyTorch 2.11.0 installation (tested with cu126 on Windows). In a separate environment install the remaining dependencies with `python -m pip install -r requirements.txt`. Do not use Python's optimized mode because integrity checks use assertions.

Get the processed Baby, Sports and Clothing datasets from the [FREEDOM project](https://github.com/enoche/FREEDOM). In each folder `data/<dataset>/` place `<dataset>.inter`, `image_feat.npy` and `text_feat.npy`. Use lower-case dataset names. The inputs must match [the nine SHA-256 digests](evidence/inputs.json). The interaction columns are userID, itemID, rating, timestamp and x_label. The public split labels 0, 1, 2 mean train, validation and test. The modality features are 4096 and 384 dimensional and are normalized before use. No raw reviews are required.

~~~bash
python recommender/pipeline.py baby
python recommender/pipeline.py sports
python recommender/pipeline.py clothing
~~~

These commands only verify the files. Run on AC power with at least 15 GiB of free disk space in addition to working files. The next command explicitly opts into training for one dataset. Change the dataset name for the other two. Use a clean checkout for a fresh fit. Do not mix generated artifacts across revisions.

~~~bash
python recommender/pipeline.py baby --train --noise
~~~

The single-dataset pipeline fits eight model settings at seeds 42, 43, 44. It runs validation calibration, the main comparison, a local MM-GF grid, and optionally the perturbation sweep. New output goes to `artifacts/`. The full historical ledger includes other seeds, exploratory variants and additional stage-II checks. The new pipeline targets the matched comparison rather than replaying all 132 historical runs. It can resume its own checkpoints. Only use trusted local artifacts. CUDA top-k tie handling can vary.

## Configuration and metrics

- Embedding width 64, BPR minibatches of 2048, up to 150 epochs. Check validation NDCG@20 every five epochs and stop after six checks without improvement. Adam learning rates are 0.001 for ranking and 0.0001 for the separate contrastive update.
- `mgcl+pair` combines behavioral and text retrieval. `trust+trust` uses fixed trust rules for graph propagation and ranking. `adapt_hard+adaptive` uses item-level weighting, reverse-link repair, protected hard negatives and adaptive retrieval. First-quarter minibatch users get 16 hard-negative candidates each. Protection excludes train positives and certain supported neighbors. If no eligible candidate survives, use the ordinary negative.
- For a link, evidence strength is 1 − (1 − 0.85m)(1 − 0.90o)(1 − min(c/4,1)). Here m is same-view reciprocity, o is support from a different view in either direction and c counts common successors. View reliability q is the weighted average over outgoing edges. The source multiplier is 0.2 + 0.8q with an additional history adjustment on the co-interaction view. The coefficients are heuristics. The six prior choices use validation at 80% clean and 20% randomly rewired (30% corruption). See [selected priors](evidence/priors.json).
- User-average binary full-catalog NDCG and recall at 20. Only training interactions are masked at test time. The [paired intervals](evidence/06_paired.csv) use 5,000 resamples of users after averaging each user's scores over seeds. Two-sided paired user t tests with Holm adjustment across datasets are [reported by endpoint](evidence/06_holm.csv). Intervals are conditional on the trained models. Additional ablations are exploratory.
- The random stress replaces 0, 10, 20, 30 or 40 percent of directed neighbor slots at inference. The shift test permutes 40% of node identities independently per view. It preserves within-view local structure. Significance is computed on differences in absolute score changes, while plotted percentage losses are relative to each method's clean score.
- Training ledger times include three long gaps in stage III totalling about 5.55 h. Use [covered intervals](evidence/05_cost_snapshot.csv) for sampled GPU estimates, approximately 1.043 kWh across ranking queues. These estimates include other board activity and omit unsampled periods. Agent inference is separate. No language model contributed to recommendation scores.

## Files

- `evidence/06_all_variants.csv` retains fixed, one-way and unfiltered alternatives. `fixed` disables per-item view weights but keeps reverse repair. `oneway` disables reverse repair. `unfiltered` removes both edge filtering and repair.
- `evidence/08_history_groups.csv` summarizes user subgroups. `08_latency.csv` records offline full-catalog timings, not online per-query latency.
- `artifacts/results/<dataset>/main.csv` contains fresh model scores. Compare MM-GF in `artifacts/mmgf/<dataset>/done.json` separately. CIs and noise results are generated under the dataset results folder. The published Holm table is a historical aggregate.
