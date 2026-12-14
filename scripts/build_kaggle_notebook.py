"""Package the self-contained CLIP worker into an importable Kaggle notebook.

This command writes notebook code only; it never downloads weights or runs
image encoding. Run it again after editing features/clip_cache.py.
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_notebook():
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})

    def code(text):
        cells.append({
            "cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True),
        })

    markdown("""# Week 5: encode H&M product images and text on Kaggle

1. Import this notebook into a private Kaggle notebook.
2. Add the official **H&M Personalized Fashion Recommendations** competition as an Input.
3. In Session options, enable an NVIDIA GPU and Internet. No API key is needed inside this notebook.
4. Run a **preview** of 500 articles interactively. Check the paths, GPU, counts and neighbor grid.
5. Set MODE to **full**, then use **Save Version -> Save & Run All** with GPU enabled.
6. Download `week5_clip_full.zip` from the finished version's Output.

This notebook encodes static product data with a frozen pretrained encoder. It reads `articles.csv` and images, not user IDs, purchases or evaluation labels. Full mode encodes every supplied article; the local recommender still uses its frozen eligible catalog and joins vectors by string item ID.

The embedded worker makes the notebook self-contained. You do not need to upload the repository, your environment, or customer data. One GPU is used even if the selected machine exposes two.
""")

    markdown("""## 1. Configuration

Edit this cell for preview/full mode. Keep preview and full separate. Start with batch64; reduce it to32 or16 if the GPU reports out-of-memory.

For a fresh run keep RESUME_ROOT=None. To resume a saved partial version, attach that notebook's outputs as an Input and set RESUME_ROOT to its `week5_clip/full` directory. Cache identities are checked before any saved chunk is reused.
""")
    code('''from pathlib import Path

MODE = "preview"                 # Change to "full" after checking the preview.
PREVIEW_ITEMS = 500
BATCH_SIZE = 64
CHUNK_SIZE = 2048
NUM_WORKERS = 2
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

DATA_ROOT = None                  # Set to a Path copied from Input if autodetection fails.
OUTPUT_BASE = Path("/kaggle/working/week5_clip")
RESUME_ROOT = None                # Example: Path("/kaggle/input/my-previous-output/week5_clip/full")
MAX_NEW_CHUNKS = None             # Optional: finish a partial version after N new chunks.

if MODE not in {"preview", "full"}:
    raise ValueError("MODE must be preview or full")
''')

    markdown("""## 2. Find the competition files and check GPU access

If source detection fails, use the Input file browser to locate the folder containing both `articles.csv` and `images`, then set DATA_ROOT above. Inputs are read-only; generated files go into `/kaggle/working`.
""")
    code('''import torch

if DATA_ROOT is None:
    candidates = [
        Path("/kaggle/input/h-and-m-personalized-fashion-recommendations"),
        Path("/kaggle/input/competitions/h-and-m-personalized-fashion-recommendations"),
    ]
    candidates += [path.parent for path in Path("/kaggle/input").glob("*/articles.csv")]
    candidates += [path.parent for path in Path("/kaggle/input").glob("*/*/articles.csv")]
    DATA_ROOT = next((path for path in candidates
                      if (path / "articles.csv").is_file() and (path / "images").is_dir()), None)
if DATA_ROOT is None:
    raise FileNotFoundError("Attach official H&M data, then set DATA_ROOT to the articles/images folder.")
DATA_ROOT = Path(DATA_ROOT)
assert (DATA_ROOT / "articles.csv").is_file()
assert (DATA_ROOT / "images").is_dir()
if not torch.cuda.is_available():
    raise RuntimeError("Enable an NVIDIA GPU in Kaggle Session options, restart, then rerun.")
print("Data:", DATA_ROOT)
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Visible GPUs:", torch.cuda.device_count(), "(worker uses cuda:0)")
''')

    markdown("""## 3. Install the encoder package

Kaggle already supplies the GPU PyTorch environment. This cell pins its installed PyTorch/torchvision versions while adding OpenCLIP, so it does not replace them with the laptop's CPU packages. Internet must be enabled for installation and the initial pretrained-weight download.
""")
    code('''import importlib.metadata as package_metadata
import subprocess
import sys
from packaging.version import Version

if Version(package_metadata.version("torch").split("+")[0]) < Version("2.6"):
    raise RuntimeError("Select a current Kaggle GPU environment with PyTorch >=2.6.")
constraints = Path("/kaggle/working/clip_constraints.txt")
constraints.write_text("\\n".join(
    f"{name}=={package_metadata.version(name)}" for name in ["torch", "torchvision"]
) + "\\n", encoding="utf-8")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet",
    "open_clip_torch==4.2.1", "--constraint", str(constraints),
])
print("OpenCLIP:", package_metadata.version("open_clip_torch"))
''')

    markdown("""## 4. Write the embedded encoding worker

Run this cell unchanged. It writes the project's self-contained worker into the cloud session so data-loading workers can import it.
""")
    worker = (PROJECT_ROOT / "features" / "clip_cache.py").read_text(encoding="utf-8")
    code("%%writefile /kaggle/working/clip_cache_worker.py\n" + worker)

    markdown("""## 5. Encode images and text

Weights stay frozen. Missing/unreadable images keep their row, with a zero vector and an availability flag. Text features use the paired encoder. Outputs are float32 normalized vectors.

Chunks are saved as work completes. A complete cache is assembled only after every chunk validates. The manifest reports rows, available content, encoder identity, packages and checksums.
""")
    code('''import importlib
import sys

if "/kaggle/working" not in sys.path:
    sys.path.insert(0, "/kaggle/working")
import clip_cache_worker
importlib.reload(clip_cache_worker)

CACHE_DIR = clip_cache_worker.run_encoding(
    DATA_ROOT, OUTPUT_BASE, mode=MODE, preview_items=PREVIEW_ITEMS,
    batch_size=BATCH_SIZE, chunk_size=CHUNK_SIZE, num_workers=NUM_WORKERS,
    resume_root=RESUME_ROOT, max_new_chunks=MAX_NEW_CHUNKS,
    model_name=MODEL_NAME, pretrained=PRETRAINED,
)
import json
manifest = json.loads((CACHE_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
print(json.dumps({key: manifest.get(key) for key in [
    "complete", "mode", "n_items", "embedding_dim", "counts",
]}, indent=2))
''')

    markdown("""## 6. Inspect image neighbors on Kaggle

This exports a 20-query contact sheet using available images. Each row shows one query and its five nearest image neighbors. Review product IDs, visual similarity, category mistakes, duplicates and background effects. These are static representation checks; local purchase evaluation will filter the frozen catalog.
""")
    code('''import numpy as np
from PIL import Image, ImageDraw, ImageOps
from IPython.display import display

if not manifest.get("complete"):
    print("Partial cache saved. Attach its output to a new run to resume; gallery and ZIP wait until complete.")
else:
    item_ids = np.load(CACHE_DIR / "item_ids.npy", allow_pickle=False)
    image_vectors = np.load(CACHE_DIR / "image_embeddings.npy", mmap_mode="r", allow_pickle=False)
    available = np.load(CACHE_DIR / "image_available.npy", allow_pickle=False)
    valid_rows = np.flatnonzero(available)
    if len(valid_rows) < 2:
        raise RuntimeError("Too few usable images for visual inspection; check data paths and encoding flags.")
    rng = np.random.default_rng(42)
    queries = rng.choice(valid_rows, size=min(20, len(valid_rows)), replace=False)
    scores = image_vectors[queries] @ image_vectors.T
    scores[:, ~available] = -np.inf
    width, height, columns = 150, 185, 6
    canvas = Image.new("RGB", (width * columns, height * len(queries)), "white")
    draw = ImageDraw.Draw(canvas)
    for row_number, query in enumerate(queries):
        scores[row_number, query] = -np.inf
        neighbors = np.argsort(-scores[row_number], kind="stable")[:min(5, len(valid_rows) - 1)]
        for column, item_row in enumerate([query, *neighbors]):
            item_id = str(item_ids[item_row])
            image_path = DATA_ROOT / "images" / item_id[:3] / f"{item_id}.jpg"
            try:
                with Image.open(image_path) as photo:
                    tile = ImageOps.contain(photo.convert("RGB"), (width, height - 40))
            except (OSError, ValueError):
                tile = Image.new("RGB", (width, height - 40), "lightgray")
                print("Could not reopen gallery image:", image_path)
            x, y = column * width, row_number * height
            canvas.paste(tile, (x + (width - tile.width) // 2, y))
            title = "QUERY" if column == 0 else f"cos={scores[row_number, item_row]:.3f}"
            draw.text((x + 3, y + height - 35), title, fill="black")
            draw.text((x + 3, y + height - 19), item_id, fill="black")
    gallery_path = CACHE_DIR / "neighbors_preview.jpg"
    canvas.save(gallery_path, quality=90)
    print("Saved:", gallery_path)
    display(canvas)
''')

    markdown("""## 7. Package the downloadable cache

Download the **full** ZIP after the saved version finishes. It contains aligned vectors, IDs, flags, manifest and the neighbor grid; intermediate chunks stay in Kaggle outputs for resuming. A preview ZIP is useful for inspection but the local full-cache verifier deliberately rejects it.
""")
    code('''from IPython.display import FileLink

if manifest.get("complete"):
    zip_path = Path("/kaggle/working") / f"week5_clip_{MODE}.zip"
    clip_cache_worker.pack_cache(CACHE_DIR, zip_path)
    print("Saved:", zip_path)
    display(FileLink(str(zip_path)))
else:
    print("This version contains resumable chunks only. No complete-cache ZIP was created.")
''')

    markdown("""## 8. Finish the saved run and import locally

For a preview checked interactively, set MODE='full' before launching Save Version -> Save & Run All. That action starts a **new clean session**; it does not reuse interactive working files unless you attach earlier saved outputs and set RESUME_ROOT. If a full interactive run already finished, use Quick Save with its save-output option rather than starting another full encoding run.

Keep the notebook private. Once its saved version succeeds, download `week5_clip_full.zip` from Output. On the laptop, extract it into `artifacts/debug/clip` and run:

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.verify_clip_cache --cache-dir artifacts/debug/clip
```

The validator checks source identity, full-item coverage, catalog coverage, array order/shapes, flags, checksums and unit norms. It does not require a local GPU or OpenCLIP. Later retrieval must join by item ID, not array row position. Image/text/combined purchase-retrieval comparisons are the next local Week 5 step; these cached features are reused for all of them.
""")

    for index, cell in enumerate(cells):
        cell["id"] = f"week5-kaggle-{index}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def main():
    path = PROJECT_ROOT / "notebooks" / "week5_kaggle_encode.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(f"Created unexecuted Kaggle notebook: {path}")


if __name__ == "__main__":
    main()
