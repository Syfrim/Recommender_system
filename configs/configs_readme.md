Dataset, split, model and experiment settings

`splits.json` fixes the prepared data paths, chronological intervals and
candidate budget. `baselines.json` configures the Week 4 methods.

`content.json` configures the Week 5 frozen-feature experiment:

| Setting | Meaning |
| --- | --- |
| `modalities` | Compare image, text and combined product vectors. |
| `history_weightings` | Compare equal weights with recency weights. |
| `half_life_days` | For recency pooling, a purchase this many days older receives half the weight. |
| `image_weight` | Image weight in the combined vector; text receives `1 - image_weight`. |
| `fallback_window_days` | Lookback for distinct-buyer popularity when content retrieval cannot fill the list. |
| `sparse_history_max_items` | Upper bound of the sparse-history slice, measured in distinct historical products. |
| `hypothesis` | Expected behavior recorded before inspecting validation results. |

The default is six content methods: three modalities times two pooling
methods. These settings do not fine-tune CLIP. Use C to compare the methods;
keep D reserved. The evaluation command is documented in
`retrieval/retrieval_readme.md`.
