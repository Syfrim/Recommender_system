Popularity, item co-occurrence, embedding retrieval and candidate unions

Week 4 implements seven baselines using `retrieve(user_context, cutoff, k)`:

| Model | Implementation |
| --- | --- |
| Request-seeded random eligible items | `popularity.RandomRetriever` |
| Global popularity | `popularity.PopularityRetriever` |
| Recent popularity over 7 and 28 days | `popularity.PopularityRetriever` |
| Category-conditioned recent popularity | `popularity.CategoryPopularityRetriever` |
| Normalized item co-occurrence | `cooccurrence.CooccurrenceRetriever` |
| ID matrix factorization trained with BPR | `matrix_factorization.MatrixFactorizationRetriever` |

Run these commands yourself from the repository root, in this order:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_bpr
.\.venv\Scripts\python.exe -m scripts.evaluate_baselines
```

Settings are in `configs/baselines.json`; dates, data paths and candidate
budget are in `configs/splits.json`. Both entry points accept `--config`
and `--baselines-config` paths. The implementation uses the installed
Python/PyTorch stack and sparse Python counters; no SciPy installation is
required. The BPR defaults use CPU, 32 dimensions and 10 epochs.

The training command writes `artifacts/<run>/bpr/`: the checkpoint, ID
mappings, settings, epoch loss/runtime CSV and a training manifest. BPR
targets and item co-occurrence statistics use A only. Earlier configured
history supplies historical context. BPR negatives must have been globally
observed before the positive's date and exclude that user's earlier purchases
and every same-day positive. Later purchases are never used to construct
that mask. Sampled alternatives are unobserved items, not verified dislikes.

The evaluation command evaluates C only, using the Week 3 runner and the
same frozen catalog/request population for every model. Popularity counts
distinct buyers among the prepared cohort, using events strictly before
each request. Category preferences count the user's purchase records in
the configured recent window. Learned similarities and BPR weights stay
frozen after A; user histories and historical popularity can update.
Previously purchased items remain eligible. Unknown users and unsupported
items use recent-popularity fallbacks. Fallback scores are placed below
personalized scores so the shared runner preserves their intended order.

For the default debug configuration, outputs after execution are:

```text
artifacts/debug/bpr/
  checkpoint.pt
  config.json
  user_mapping.json
  item_mapping.json
  training_log.csv
  training_manifest.json
artifacts/debug/baselines/C/
  <model>/per_request.parquet
  <model>/recommendations.parquet
  <model>/aggregate.json
  baseline_candidates.parquet
  comparison_manifest.json
reports/debug/
  week4_baselines.csv
  week4_errors.csv
```

`week4_baselines.csv` records validation metrics, metric populations,
catalog/target coverage and runtime. Setup means construction or checkpoint
loading; BPR training time is recorded separately in its training manifest.
The combined candidate file is streamed to Parquet so all models' outputs
need not be retained in memory together. Each model's output retains the
runner's explicit definitions and denominators.

The best baseline is selected by C NDCG@10, then Recall@100, then model name.
The error CSV contains up to ten successes and ten failures, selected with a
seeded hash. Success means a relevant top-ten item; failure means eligible
targets exist but no relevant item appears in the top ten. If fewer examples
exist, all available examples are used. Target metadata, historical source
records and recommendation details are included. Human explanation columns
are left blank. Differing previous review CSVs are archived before a rerun
replaces the current queue.

Open `reports/week4_error_analysis.ipynb` after running the two commands to
inspect and annotate these cases. Select the project's `.venv` kernel.
Review labels and target counts are evaluation artifacts, not model inputs.

Run the synthetic test suite independently with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

The tests use temporary synthetic data, including tiny BPR training and
end-to-end CLI-function checks. They do not execute the project dataset's
training or validation comparison. D remains reserved for the final test.

Week 5 uses the downloaded CLIP cache for content retrieval. Run this from
the project root after the full cache is in `artifacts/debug/clip`:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_content
```

The command validates cache hashes, source identity and full metadata and
catalog coverage before evaluating. It uses NumPy on CPU and the existing
Week 3 evaluator, without running CLIP or retraining BPR. It evaluates C
only, retaining the frozen catalog, all requests, repeat-purchase policy,
100-candidate default and eligible-positive metric denominator from Week 4.
The final comparison command is intended for you to execute on your data.

The six default methods are:

| Product features | Uniform history | Recency-weighted history |
| --- | --- | --- |
| Image | `clip_image_uniform` | `clip_image_recency` |
| Text | `clip_text_uniform` | `clip_text_recency` |
| Combined | `clip_combined_uniform` | `clip_combined_recency` |

`retrieval/content.py` implements `ContentRetriever.retrieve(context,
cutoff, k)` and the shared `ClipFeatures` cache loader. Product vectors are
L2-normalized. The combined vector is the normalized weighted sum of image
and text vectors, with equal weights by default. A combined product with
one missing modality uses the available modality. A product with neither
modality has no content score.

The user profile pools products purchased by that user strictly within
`[history_start, cutoff)`. Duplicate records for the same user, product and
day count once. A product purchased on different days contributes once on
each of those days; purchases on a day have no arbitrary ordering. Uniform
pooling gives those distinct purchase events equal weight. Recency pooling
uses `2 ** (-age_days / half_life_days)`, with a 14-day half-life by default.
The pooled profile is normalized and scored against eligible products by
cosine similarity. Previously purchased products remain eligible.
Historical products outside the candidate catalog can inform the profile
if their vectors exist in the full cache.

The image-only method uses images only, and the text-only method uses text
only. They skip missing-modality history and candidates. An empty or zero
profile, or too few content candidates, triggers a deterministic 28-day
popularity fallback based only on events before the request. This fallback
uses no text in the image-only experiment. Fallback scores stay below all
content scores, including negative cosine scores. Coverage and fallback
counts are saved so the contribution of content remains visible.

Edit `configs/content.json` before running to change the modalities,
history weighting, fusion weight, half-life or hypothesis. The default
hypothesis is that visual features may help customers with 1–5 historical
products. This is an expectation to test, not a measured result. All
settings and the hypothesis are saved with the run. Optional paths are
available through `--config`, `--baselines-config`, `--content-config`,
`--cache-dir` and `--output-dir`; inspect `--help` for usage.

Outputs for the default debug run are:

```text
artifacts/debug/content/C/
  <model>/per_request.parquet
  <model>/recommendations.parquet
  <model>/aggregate.json
  run_manifest.json
reports/debug/
  week5_content.csv
  week5_comparison.csv
  week5_history_slices.csv
```

The content table reports Recall@100, NDCG@10, MRR@10, coverage and runtime.
The comparison table also includes compatible saved Week 4 baselines. A
saved baseline must match the benchmark and evaluation population; stale
results are not silently reused. Recent-popularity references can be
evaluated afresh when compatible saved results are absent. Existing Week 4
outputs are not rewritten.

The history-slice table separates customers with no historical products,
1–5 products and more than 5 products, using the configured threshold.
Metrics within each slice average only requests with eligible future
purchases; inspect the support counts before interpreting a difference.
An empty slice has no measured metric. Use the same weighting to compare
combined against text-only when assessing the contribution of images.
Report losses and gains as observed; a visually plausible gallery does not
establish an improvement in purchase prediction.
