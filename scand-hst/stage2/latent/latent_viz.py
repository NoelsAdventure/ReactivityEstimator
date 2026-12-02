"""Stage 2A human-action latent figures (STARS paper Fig. 2B style): muHuman of the frozen encoders, PCA and t-SNE, STARS row vs hybrid row.

muHuman = columns 128:256 of the saved latents (saved layout is [muRobot | muHuman], posterior means from the frozen checkpoint in inference mode, no sampling,
no logits). One point = one real person-window; robot nodes and padded people are not in the file. Labels only pick the declared view and colour the points.
Each projection is fitted separately per encoder on exactly the instances shown in that view of that split. Settings are fixed in advance (below), not tuned.

Usage: python stage2/latent/latent_viz.py --split dev     (also: train, test; each split gets its own files)
"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import sklearn
sys.path.insert(0, str(_SELF.parents[1]))
from common import CLASSES, OUT, load_store, split_indices, target_nodes

SEED, PERPLEXITY, TSNE_ITERS = 0, 30, 1000
RUNS = {"STARS (retrained)": "stars_release_m_s0", "Ours (HST hybrid)": "hybrid_release_m_s0"}
COL = {"avoid": "#d62728", "follow": "#1f77b4", "overtake": "#2ca02c", "yield": "#ff7f0e", "not_consider": "#9a9a9a"}
VIEWS = {"avoid_follow": ["avoid", "follow"], "all5": CLASSES}

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev"); a = ap.parse_args()
store = load_store(); sp = split_indices(store); rows, slots, y = target_nodes(store, sp[a.split])
out = OUT / "latent_viz" / a.split; out.mkdir(parents=True, exist_ok=True)
meta = pd.DataFrame({"episode": store["episode"][rows], "person_id": store["person_id"][rows, slots], "recording": store["recording"][rows], "split": a.split,
                     "label": [CLASSES[i] for i in y]})
emb = {}
for name, run in RUNS.items():
    lat = np.load(OUT / run / "latents.npz")[a.split]
    assert lat.shape == (len(meta), 256), (lat.shape, len(meta))
    emb[name] = lat[:, 128:]  # muHuman only
np.savez_compressed(out / "embeddings_muHuman.npz", **{RUNS[k]: v for k, v in emb.items()})
meta.to_csv(out / "point_metadata.csv", index=False)

coords, cfg_views, counts = {}, {}, {}
for view, classes in VIEWS.items():
    use = meta.label.isin(classes).values
    counts[view] = meta[use].label.value_counts().reindex(classes, fill_value=0).to_dict()
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.6)); plt.rcParams["svg.fonttype"] = "none"
    cfg_views[view] = {"fit_instances": int(use.sum()), "classes": classes, "pca_explained_variance": {}}
    for r, (name, X) in enumerate(emb.items()):
        Xv = X[use]
        pca = PCA(n_components=2, random_state=SEED, svd_solver="full"); P = pca.fit_transform(Xv)
        ts = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", learning_rate="auto", max_iter=TSNE_ITERS, random_state=SEED, metric="euclidean"); Tt = ts.fit_transform(Xv)
        cfg_views[view]["pca_explained_variance"][RUNS[name]] = [float(v) for v in pca.explained_variance_ratio_]
        cfg_views[view].setdefault("tsne_kl", {})[RUNS[name]] = float(ts.kl_divergence_)
        for c, (proj, Z) in enumerate((("PCA", P), ("t-SNE", Tt))):
            for k, nm in enumerate(("1", "2")): coords.setdefault((view, RUNS[name], proj), {})[nm] = Z[:, k]
            ax = axs[r, c]; lab = meta.label.values[use]
            for cls in (classes[::-1] if view == "all5" else classes):  # majority class drawn first so rare classes stay visible
                m = lab == cls
                ax.scatter(Z[m, 0], Z[m, 1], s=14 if view == "avoid_follow" else 9, c=COL[cls], alpha=0.8 if view == "avoid_follow" else 0.65, linewidths=0, label=f"{cls} ({m.sum()})")
            ev = pca.explained_variance_ratio_
            ax.set_title(f"{name} · {proj}" + (f" (PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%})" if proj == "PCA" else ""), fontsize=10.5)
            ax.set_xticks([]); ax.set_yticks([]); [s.set_color("#bbbbbb") for s in ax.spines.values()]
            if r == 0 and c == 0: ax.legend(frameon=False, fontsize=9, loc="best", markerscale=1.6)
    fig.suptitle(f"muHuman, {a.split} split, {'avoid vs follow' if view == 'avoid_follow' else 'all five classes'} · Stage 2A, released motion only", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / f"latent_{view}.png", dpi=150); fig.savefig(out / f"latent_{view}.svg"); plt.close(fig)

rows_ = []
for (view, run, proj), d in coords.items():
    use = meta.label.isin(VIEWS[view]).values
    rows_.append(pd.DataFrame({"view": view, "run": run, "projection": proj, "episode": meta.episode[use].values, "person_id": meta.person_id[use].values,
                               "label": meta.label[use].values, "x": d["1"], "y": d["2"]}))
pd.concat(rows_).to_csv(out / "projection_coordinates.csv", index=False)
shas = {RUNS[k]: json.loads((OUT / RUNS[k] / "probe_results.json").read_text())["checkpoint_sha"] for k in RUNS}
cfg = {"split": a.split, "n_instances": int(len(meta)), "runs": RUNS, "checkpoint_sha256_prefix": shas, "seed": SEED, "pca": {"n_components": 2, "svd_solver": "full", "scaling": "none (raw posterior means, centred by PCA)"},
       "tsne": {"perplexity": PERPLEXITY, "max_iter": TSNE_ITERS, "init": "pca", "learning_rate": "auto", "metric": "euclidean", "random_state": SEED},
       "sklearn": sklearn.__version__, "class_counts": counts, "views": cfg_views, "labels_used_for": "view selection and colour only",
       "projection_fit": "separately per encoder, on exactly the instances of the view in this split (no other split, no labels as input)",
       "command": f"source ~/venvs/scand-hst/bin/activate && cd scand-hst && python stage2/latent/latent_viz.py --split {a.split}"}
(out / "config.json").write_text(json.dumps(cfg, indent=1)); (out / "command.txt").write_text(cfg["command"] + "\n")
print(json.dumps({"counts": counts, "pca_ev": {v: cfg_views[v]["pca_explained_variance"] for v in cfg_views}, "tsne_kl": {v: cfg_views[v]["tsne_kl"] for v in cfg_views}}, indent=1))
