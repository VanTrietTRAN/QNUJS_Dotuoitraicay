# %% [markdown]
# DG37 · Notebook 3 (stage 1): builds the data from three public datasets

Runs on the **CPU** (Accelerator: None), about 15 to 20 minutes. This notebook trains nothing.

**Attach before running** (*Add Input* on the right), only three datasets:
1. `sriramr/fruits-fresh-and-rotten-for-classification`
2. `swoyam2609/fresh-and-stale-classification`
3. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Press **Save Version → Save & Run All (Commit)**. When it is done, the last line prints `NOTEBOOK 3 DONE`. The output contains only hashes and lists, no images.
# %% file dg37_data.py
# %% file dg37_stage1_data.py
# %%
import json, os, platform, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd, PIL
sys.path.insert(0, os.getcwd())
import dg37_data as dl, dg37_stage1_data as g1

T0 = time.time()
INP = Path(os.environ.get("DG37_INP", "/kaggle/input"))
OUT = Path(os.environ.get("DG37_OUT", "/kaggle/working")) / "dg37_stage1"
OUT.mkdir(parents=True, exist_ok=True)
TT = {"version": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pillow": PIL.__version__}}
ORIG_DATASET, SLUG = {}, {dd.split("/")[1] for dd in dl.DATASET.values()}
for dataset_name, dd in dl.DATASET.items():
    d = dl.find_folder(INP, dd.split("/")[1], skipped=SLUG)
    if d is None and INP == Path("/kaggle/input"):  # not attached: try to let Kaggle attach it
        try:
            import kagglehub
            d = Path(kagglehub.dataset_download(dd))
        except Exception as e:
            print(f"Could not attach automatically: {dd}: {e}")
    if d is None:
        raise FileNotFoundError(f"Dataset not attached: {dd}. Press Add Input, search for exactly this name and run again.")
    ORIG_DATASET[dataset_name] = d
    print(f"{dataset_name:12s} {d}")
# %% [markdown]
## Step 1. SHA-256 of the three datasets, removal of byte-identical images and of images with two labels
# %%
B = pd.concat([dl.dataset_hashes(t, ORIG_DATASET[t]) for t in dl.DATASET], ignore_index=True)
nd, name, conflict = g1.image_table(B)
TT.update(n_files=B.dataset.value_counts().to_dict(), n_images_each_dataset=B.groupby("dataset").sha256.nunique().to_dict(), union_distinct_images=int(B.sha256.nunique()), images_with_two_labels=conflict)
print(f"Union of the three datasets: {B.sha256.nunique():,} distinct images; dropped {len(conflict)} images with two labels; left {len(nd):,} | {time.time()-T0:.0f} seconds")
# %% [markdown]
## Step 2. Hashes of eight orientations and clusters
Same rules as in notebook 1, but using only the file names of the three public datasets.
# %%
V = dl.run_thread(dl.read_hash_image, [ORIG_DATASET[b] / t for b, t in zip(nd.dataset, nd.file)], "hash the images", new=4096)
rotten = np.array([isinstance(v, str) for v in V])
TT["unreadable_images"] = nd.sha256[rotten].tolist()
print("Images that cannot be read, dropped:", int(rotten.sum()))
nd = nd[~rotten].reset_index(drop=True)
A = np.array([v for v in V if not isinstance(v, str)], dtype=np.uint64)
pair = dl.pair_near_duplicate(A, p_max=6, d_max=8)
datasets = nd.datasets
nd, jump, threshold = dl.make_clusters(nd, name, pair)
nd["datasets"] = datasets
TT.update(threshold=list(threshold), n_images=len(nd), n_clusters=int(nd.cluster.nunique()), largest_cluster=int(nd.cluster.value_counts().max()))
print(jump.round(4).to_string(index=False))
print(f"Threshold used: pHash ≤ {threshold[0]}, dHash ≤ {threshold[1]}: {len(nd):,} images → {TT['n_clusters']:,} clusters | {time.time()-T0:.0f} seconds")
# %% [markdown]
## Step 3. Splits and automatic checks
# %%
train, test, scored, split, passed = g1.right(nd, name)
print("\n".join("OK: " + x for x in passed))
print("\nPart 1, union A + B + C (10 split pairs):"); print(pd.DataFrame(split["abc"]).to_string(index=False))
print("\nPart 2, dataset A alone by capture time (10 parts):"); print(pd.DataFrame(split["A"]).to_string(index=False))
q = scored[scored.group == "abc"]
q = q.assign(produce_group=(nd.category + "/" + nd.label).values[q.pos], related=q.level != "without")
tables = q.groupby(["produce_group", "related"]).size().unstack(fill_value=0)
print("\nNumber of scored images by group (sum over 10 pairs):"); print(tables.to_string())
TT.update(split=split, checked=passed, scored_by_group={str(k): {str(a): int(b) for a, b in v.items()} for k, v in tables.to_dict("index").items()}, by_dataset=nd.datasets.value_counts().to_dict(), by_group=(nd.category + "/" + nd.label).value_counts().sort_index().to_dict())
TT["package_hash"] = g1.package_hash(nd, train, scored)
dl.write(nd, OUT / "images.csv"); dl.write(scored, OUT / "scored.csv"); dl.write(jump, OUT / "threshold_sensitivity.csv")
dl.write(pair.assign(sha_a=nd.sha256.values[pair.i], sha_b=nd.sha256.values[pair.j])[["sha_a", "sha_b", "dp", "dd", "direction"]], OUT / "pair_near_duplicate.csv")
np.savez_compressed(OUT / "split.npz", **{k: v.astype(np.int32) for k, v in train.items()}, **{f"test__{k:02d}": v.astype(np.int32) for k, v in test.items()})
TT["secs"] = round(time.time() - T0)
(OUT / "summary_stage1.json").write_text(json.dumps(TT, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
shutil.make_archive(str(OUT.parent / "dg37_stage1_data"), "zip", OUT)
print("\nData package hash:", TT["package_hash"])
print(f"NOTEBOOK 3 DONE after {TT['secs']//60} min. Download dg37_stage1_data.zip to 3_results and check it before running notebook 4.")
