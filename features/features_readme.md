Used for historical aggregates, image features and text features

Week 5 GPU encoding is packaged in `notebooks/week5_kaggle_encode.ipynb`.
Import this notebook into Kaggle; it embeds `features/clip_cache.py`, so no
repository, customer histories, checkpoint or custom dataset upload is needed.
Attach the official H&M competition data as a notebook Input and enable an
available NVIDIA GPU plus Internet in Session options. Keep the notebook
private and complete Kaggle's account/data-access prompts if required.

Run the default 500-product preview interactively first. Check that CUDA is
available, the original articles/images are found, image/text counts are
plausible and the neighbor contact sheet shows matching product IDs. Then
change `MODE` to `full` and launch **Save Version -> Save & Run All** with the
GPU enabled. This starts a clean cloud session. It will not inherit files
from the interactive session unless previous saved outputs are explicitly
attached as Input and `RESUME_ROOT` points to that cache.

The notebook reads every row of `articles.csv` and its corresponding image.
All static article features are encoded for convenience; purchase labels
and transaction logs are never read. Local purchase retrieval must still
select the fixed eligible catalog by item ID. Encoding an item does not
make it eligible for recommendations.

The model is frozen `ViT-B-32` with `laion2b_s34b_b79k` weights. Image and text
features share a canonical string-ID order. Available embeddings are float32
and L2-normalized; unavailable content keeps a zero row and a false mask.
Missing and unreadable images are recorded separately. Intermediate chunks
are written atomically, checked before reuse, and assembled into a complete
cache only after all chunks are present. GPU/model exceptions are not
silently interpreted as missing content.

For a partial saved run, attach its output to a subsequent notebook and set
`RESUME_ROOT` to the folder containing the cache's `chunks` directory.
Resume requires matching articles, row IDs, weights, preprocessing, tokenizer,
text template, precision and dimensions. `MAX_NEW_CHUNKS` can stop a run
normally after a limited number of new chunks so its output can be saved.
Partial caches have no complete-cache download ZIP.

When the full saved version succeeds, download `week5_clip_full.zip` from
Output. Extract its contents into `artifacts/debug/clip` on the laptop:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\week5_clip_full.zip" -DestinationPath '.\artifacts\debug\clip'
.\.venv\Scripts\python.exe -m scripts.verify_clip_cache --cache-dir artifacts/debug/clip
```

The ZIP contains:

```text
item_ids.npy
image_embeddings.npy
text_embeddings.npy
image_available.npy
text_available.npy
image_status.npy
feature_manifest.json
neighbors_preview.jpg
```

The CPU-only verifier checks complete/full mode, the original articles hash,
all-item and frozen-catalog coverage, file hashes, exact aligned shapes,
string IDs, availability/status flags, finite vectors and unit norms. It
reads the arrays in bounded chunks without rewriting them. A preview is
deliberately rejected as an incomplete substitute for the full benchmark.

Images remain in Kaggle. The exported grid supports visual-neighbor review;
inspect its twenty query rows and note background/category/ID failures.
Next, use these cached vectors in the local image-only, text-only and
combined purchase-retrieval comparisons. Reuse the same vectors for all
ablations; keep the benchmark catalog and metric denominators unchanged.

If the worker source changes, rebuild the uploadable notebook with:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_kaggle_notebook
```

The notebook and cache tests use synthetic inputs. Local validation does not
claim to benchmark or execute Kaggle's actual GPU environment.

After downloading and verifying the full cache, run the purchase-retrieval
experiment from the project root:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_content
```

This CPU command reuses the downloaded vectors. It does not load OpenCLIP,
download weights or encode images again. It compares image, text and
combined features with uniform and recency-weighted historical pooling.
See `retrieval/retrieval_readme.md` for the scoring rules, missing-content
handling and output files.
