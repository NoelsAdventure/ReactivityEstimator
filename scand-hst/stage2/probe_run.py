"""Stage 2A frozen probe: Linear(256,5) on concat(muRobot, muTargetHuman) from saved frozen latents, over saved label-budget subsets.

Latents come from a trained encoder in inference mode (posterior means), so the probe cannot change it; the checkpoint hash is recorded before and
after anyway. Probe-label subsets are uniform, label-independent, nested within a seed, saved to stage2a/label_subsets.json and shared by every model.
The dev split (all its labels) selects the probe epoch; that validation access is the same for every budget and model. Test is scored once per fit,
never used to choose anything. Usage: python stage2/probe_run.py <run_dir> [<run_dir> ...]
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, fit_probe, label_subsets, load_store, metrics, probe_predict, split_indices, target_nodes

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]

store = load_store(); sp = split_indices(store)
y = {s: target_nodes(store, sp[s])[2] for s in sp}
sub_path = OUT / "label_subsets.json"
if not sub_path.exists(): sub_path.write_text(json.dumps(label_subsets(len(y["train"]))))
subs = json.loads(sub_path.read_text())
for rd in sys.argv[1:]:
    rd = Path(rd); lat = np.load(rd / "latents.npz")
    ck = next(rd.glob("best.*")); h0 = sha(ck)
    res = {"run": rd.name, "checkpoint_sha": h0, "n_train_people": len(y["train"]), "dev_labels_used_for_epoch_selection": len(y["dev"]), "fits": {}}
    for name, ids in subs.items():
        ids = np.array(ids)
        lin, dev_f1 = fit_probe(lat["train"][ids], y["train"][ids], lat["dev"], y["dev"], seed=int(name.split("_")[1]))
        res["fits"][name] = {"n_probe_labels": int(len(ids)), "train_support": np.bincount(y["train"][ids], minlength=5).tolist(), "dev_macro_F1_5": dev_f1,
                             "dev": metrics(y["dev"], probe_predict(lin, lat["dev"])), "test": metrics(y["test"], probe_predict(lin, lat["test"]))}
    assert sha(ck) == h0, "encoder checkpoint changed during probing"
    (rd / "probe_results.json").write_text(json.dumps(res, indent=1))
    print(rd.name, "frozen ok", h0)
    for f in ("0.01", "0.1", "1.0"):
        r = [res["fits"][f"{f}_{s}"] for s in (0, 1, 2)]
        print(f"  {float(f):>5.0%} labels ({r[0]['n_probe_labels']}): test acc {np.mean([x['test']['accuracy'] for x in r]):.3f}  F1_3 {np.mean([x['test']['macro_F1_3'] for x in r]):.3f}  F1_5 {np.mean([x['test']['macro_F1_5_fixed'] for x in r]):.3f}")
