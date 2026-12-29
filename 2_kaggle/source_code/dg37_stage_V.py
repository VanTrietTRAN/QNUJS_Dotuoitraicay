# DG37, stage V - vision transformer (DeiT-S/16) trained in full, 24 classes, new recipe, both training sets of the second experiment. Locked plan: 1_data/PLAN_STAGE_V.md
# Reuses the training, augmentation and prediction functions of dg37_stage_cd.py UNCHANGED; only the network differs. Finishes one split before the next, stops by the clock.
import argparse, json, os, random, sys, time

import numpy as np

import dg37_stage_cd as cd
import dg37_training as hl

CH, URL = "vit_24_aug", "https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth"          # the last eight characters of the file name are the start of its sha256, checked by torch
cd.CONFIG.clear(); cd.CONFIG[CH] = ("DeiT-S/16", 24, True); N_PAIRS = 10


def ds_run(n_pairs):
    return [(k, CH, b) for k in range(n_pairs) for b in cd.SIDE]


run_name = cd.run_name


def build_net(net, n_classes, seed_id, dev):
    import timm, torch
    random.seed(seed_id); torch.manual_seed(seed_id); fake = bool(os.environ.get("DG37_WEIGHT_FAKE")); m = timm.create_model("deit_small_patch16_224", pretrained=False)
    if not fake:
        try:
            m.load_state_dict(torch.hub.load_state_dict_from_url(URL, map_location="cpu", check_hash=True, weights_only=True)["model"])
        except Exception as e:                                              # the same weights, taken from Hugging Face
            print("The first source of the weights failed, trying the second:", repr(e)[:200], flush=True); m = timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True)
    torch.manual_seed(seed_id); m.head = head = torch.nn.Linear(m.head.in_features, n_classes); m = m.to(dev, memory_format=torch.channels_last); d = {id(p) for p in head.parameters()}; return m, [p for p in m.parameters() if id(p) in d], [p for p in m.parameters() if id(p) not in d]


_config_cd = cd.run_config


def run_config(c, k, ch, b):
    return {**_config_cd(c, k, ch, b), "protocol": "stage_V", "source_hash_cd": c["source_hash_cd"], "variant": "full_network", "weights": "deit_small_patch16_224-cd65a155"}


cd.build_net, cd.run_config = build_net, run_config                   # cd.fit, cd.one_run and cd.finished call these two functions


def needed(c, k, b, secs, n_gpu, now, measured=False):
    """May this run be started. Training set 1 starts first, so there must be time for both runs of the split; training set 2 comes second and gets a slightly looser rule. measured: seconds is the time of a real run, not an estimate from a few dozen steps."""
    he = (1.06 if measured else 1.10) if b == 1 else 1.03; return now + he * secs * (2 if b == 1 and n_gpu < 2 and not cd.finished(c, k, CH, 2) else 1) <= c["deadline"]


def step_run(c, gpu):
    dev, nd, Z, store = cd._blur(c); key_name = c["TMP"] / "key_name"; key_name.mkdir(exist_ok=True); secs = json.loads((c["TMP"] / "estimate.json").read_text(encoding="utf-8"))["seconds_per_run"][CH]; measured = False
    for k, ch, b in ds_run(c["n_pairs"]):
        if cd.finished(c, k, ch, b):
            continue
        if (key_name / run_name(k, ch, b)).exists():                            # the other GPU is working on it
            continue
        if b == 1 and not needed(c, k, b, secs, c["n_gpu"], time.time(), measured):
            print(f"Time is almost up, not starting split {k}.", flush=True); return
        if b == 2 and not (cd.finished(c, k, ch, 1) or (key_name / run_name(k, ch, 1)).exists()):
            print(f"Training set 1 of split {k} was not started, stopping here.", flush=True); return
        if b == 2 and not needed(c, k, b, secs, c["n_gpu"], time.time(), measured):
            print(f"Time is almost up, not starting training set 2 of split {k}.", flush=True); return
        try:
            os.close(os.open(key_name / run_name(k, ch, b), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time(); cd.one_run(c, store, nd, Z, k, ch, b); secs, measured = time.time() - t0, True          # from the second run on, uses the measured time
        print(f"    left {(c['deadline'] - time.time()) / 60:.0f} min before the stop", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["image", "measure", "execute"]); a.add_argument("--config", required=True); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.read_config(a.config); hl.build_index = cd.build_index
    {"image": lambda: hl.step_images(c), "measure": lambda: cd.step_measure(c, a.gpu), "execute": lambda: step_run(c, a.gpu)}[a.step]()
