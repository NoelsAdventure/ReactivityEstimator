"""Person->robot latent PCA, three panels on the SAME 3,672 heuristic people (behaviour_windows people in the stage-2 train+dev nodes): MT (Multi-Transmotion,
pose latent), STARS (stars_release_m_s0), Ours (hybrid_release_m_s0). Colour = HEURISTIC person->robot label rule-v3 + veto (887 avoid), computed exactly as
compare_encoders_heuristic.py LABEL=v3veto. Each latent standardised, then PCA to 2 components (explained variance in the panel title).
Output reports/latent_figures/p2r_pca_3x1.png. Run: source ~/venvs/scand-hst/bin/activate; cd scand-hst; python stage2/latent/latent_p2r_pca_3x1.py"""
import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import os; os.environ["LABEL"] = "v3veto"
from pathlib import Path
_c = Path("stage2/compare_encoders_heuristic.py").read_text(); exec(_c[:_c.index("d = robot_feats(")])
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
ld = lambda r: np.vstack([np.load(OUT / r / "latents.npz")[s] for s in ("train", "dev")])[mi[ok]]
L = {"MT": Bl["lat1"][ok], "STARS": ld("stars_release_m_s0"), "Ours": ld("hybrid_release_m_s0")}
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2)); rng = np.random.default_rng(0)
for a, (n, X_) in zip(ax, L.items()):
    p = PCA(2, random_state=0); Z = p.fit_transform(StandardScaler().fit_transform(X_)); ev = p.explained_variance_ratio_ * 100
    o = rng.permutation(np.where(y == 0)[0]); a.scatter(Z[o, 0], Z[o, 1], s=5, c="#9aa4b1", alpha=0.45, lw=0, label=f"not avoid ({(y == 0).sum()})")
    o = np.where(y == 1)[0]; a.scatter(Z[o, 0], Z[o, 1], s=6, c="#d62728", alpha=0.6, lw=0, label=f"avoid ({y.sum()})")
    lo, hi = np.percentile(Z, 1, 0), np.percentile(Z, 99, 0); pad = (hi - lo) * 0.08; a.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); a.set_ylim(lo[1] - pad[1], hi[1] + pad[1]); a.set_title(f"{n}  (latent dim {X_.shape[1]}; PC1 {ev[0]:.1f}%, PC2 {ev[1]:.1f}%)", fontsize=10); a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.grid(alpha=.25)
ax[0].legend(fontsize=9, markerscale=3, loc="best")
fig.suptitle("Person→robot latent space (PCA), heuristic rule-v3 + veto labels, same 3,672 people (axes zoomed to the 1st–99th percentile of each PC)", fontsize=11)
R = Path("reports/latent_figures"); R.mkdir(exist_ok=True, parents=True); plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(R / "p2r_pca_3x1.png", dpi=140); print("saved")
