# %% [markdown]
# DG37 · Notebook 11: builds the page for the label check of 123 images

Runs on the **CPU** (Accelerator: None), a few minutes. No training, no GPU time.

**Attach before running** (*Add Input* on the right), three datasets:
1. `sriramr/fruits-fresh-and-rotten-for-classification`
2. `swoyam2609/fresh-and-stale-classification`
3. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Press **Save Version → Save & Run All (Commit)**. When it is done, the last line prints `NOTEBOOK 11 DONE`. Go to the **Output** tab, download `dg37_label_check.html` and open it with Chrome or Edge.

**Keep the notebook private** and do not post the file online: one of the datasets states no licence.
# %% file label_check_list.csv
# %% file label_check_page.html
# %%
import base64, csv, hashlib, io, json, os, time
from pathlib import Path
from PIL import Image, ImageOps

T0 = time.time(); PLAN_HASH, LIST_HASH = "@@PLAN@@", "@@ITEM_LIST@@"; EDGE = 720
INP, OUT = Path(os.environ.get("DG37_INP", "/kaggle/input")), Path(os.environ.get("DG37_OUT", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)
DATASET = {"sriramr": "sriramr/fruits-fresh-and-rotten-for-classification", "swoyam2609": "swoyam2609/fresh-and-stale-classification", "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset"}
with open(os.environ.get("DG37_ITEM_LIST", "label_check_list.csv"), encoding="utf-8", newline="") as f:
    DS = list(csv.DictReader(f))


def find(dataset, after=5):
    """Finds the folder of a dataset regardless of how Kaggle sets the path: takes the folder that contains the file we need."""
    sample = next(r["file"] for r in DS if r["dataset"] == dataset); cls = [INP]
    for _ in range(after):
        for d in cls:
            if (d / sample).is_file():
                return d
        cls = [c for d in cls for c in (sorted(d.iterdir()) if d.is_dir() else []) if c.is_dir()][:400]
    return None


ORIG = {}
for dataset, name in DATASET.items():
    ORIG[dataset] = find(dataset)
    if ORIG[dataset] is None:      # Add Input was forgotten: try to attach through kagglehub
        try:
            import kagglehub
            d = Path(kagglehub.dataset_download(name)); ORIG[dataset] = d if (d / next(r["file"] for r in DS if r["dataset"] == dataset)).is_file() else None
        except Exception as e:
            print("kagglehub could not attach it:", type(e).__name__, str(e)[:150])
    if ORIG[dataset] is None:
        raise FileNotFoundError(f"Dataset not attached: {name}. Press Add Input, search for exactly this name and run again.")
    print(f"{dataset:12s} {ORIG[dataset]}")


def pack(r):
    """Reads one image, checks the hash, shrinks it if large. Returns a string for direct use in the page, or an error message."""
    p = ORIG[r["dataset"]] / r["file"]
    if not p.is_file():
        return None, f"missing file {r['dataset']}/{r['file']}"
    b = p.read_bytes()
    if hashlib.sha256(b).hexdigest() != r["sha256"]:
        return None, f"file content has changed {r['dataset']}/{r['file']}"
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(b)))
    if im.mode in ("RGBA", "FOREIGN", "P"):
        im = im.convert("RGBA"); background = Image.new("RGBA", im.size, "white"); background.alpha_composite(im); im = background
    im = im.convert("RGB"); im.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS); cell = io.BytesIO(); im.save(cell, "JPEG", quality=90, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(cell.getvalue()).decode(), None


RESULTS_DIR = [pack(r) for r in DS]; err = [e for _, e in RESULTS_DIR if e]
if err:
    raise RuntimeError(f"FAILED: {len(err)} images have a problem, for example {err[:3]}. Copy this line to check.")
package = {"plan_hash": PLAN_HASH, "list_hash": LIST_HASH, "image": [[r["code"], a] for r, (a, _) in zip(DS, RESULTS_DIR)]}
page = Path("label_check_page.html").read_text(encoding="utf-8"); assert page.count("@@DATA@@") == 1
f = OUT / "dg37_label_check.html"; f.write_text(page.replace("@@DATA@@", json.dumps(package, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
for t in ("label_check_list.csv", "label_check_page.html"):      # the list contains folder names, that is, labels: keep it out of Output so that it is not opened by mistake
    if OUT == Path("/kaggle/working"): Path(t).unlink(missing_ok=True)
print(f"{len(DS)} images, all hashes correct. Plan hash {PLAN_HASH}, list hash {LIST_HASH}")
print(f"NOTEBOOK 11 DONE after {time.time() - T0:.0f} seconds. Go to the Output tab and download dg37_label_check.html ({f.stat().st_size / 1e6:.1f} MB).")
