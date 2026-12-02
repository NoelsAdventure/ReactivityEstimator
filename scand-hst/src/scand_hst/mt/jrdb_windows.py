"""JRDB (human-annotated 3D boxes + robot odometry) windows for zero-shot Multi-Transmotion, same format as v1_mt/windows.npz.

Boxes (cx, cy in the robot frame at each frame) -> global frame with the robot odometry (x, y, yaw from the quaternion). JRDB annotations are 15 Hz; every 3rd frame gives
the 5 fps grid MT expects (10 obs + 20 pred = 30 frames, 5.8 s). A window needs the target present in all 30 frames; neighbours = other pedestrians present in all 10 observed
frames within 10 m of the target's last observed position (nearest first, max 5); 1 s speed <= 3 m/s for target and neighbours (same filters as the SCAND windows); stride 1 s.
Split flag 'test' = the 9 labelled scenes in HST's JRDB TEST_SCENES (human-scene-transformer/config/jrdb/dataset_params.gin); 'train' = the other 18 labelled sequences.
Run: PYTHONPATH=src python -m scand_hst.mt.jrdb_windows
"""
import json
from pathlib import Path

import numpy as np

J = Path(__file__).resolve().parents[4] / "datasets" / "jrdb"
OUT = J / "mt_zero_shot"
HST_TEST = ["clark-center-2019-02-28_1", "forbes-cafe-2019-01-22_0", "gates-basement-elevators-2019-01-17_1", "huang-2-2019-01-25_0", "jordan-hall-2019-04-22_0",
            "nvidia-aud-2019-04-18_0", "packard-poster-session-2019-03-20_2", "svl-meeting-gates-2-2019-04-08_1", "tressider-2019-04-26_2"]
SUB, OBS_F, PRED_F, STRIDE, N_NB, RADIUS, MAX_SPEED = 3, 10, 20, 5, 5, 10.0, 3.0  # STRIDE in 5 fps frames (= 1 s)


def load_scene(name):
    lab = json.load(open(J / "train_dataset/labels/labels_3d" / f"{name}.json"))["labels"]
    odo = json.load(open(J / "processed/odometry/train" / f"{name}.json"))["odometry"]
    keys = sorted(lab)[::SUB]
    ids = sorted({b["label_id"] for k in keys for b in lab[k] if b["label_id"].startswith("pedestrian")})
    col = {l: i for i, l in enumerate(ids)}
    P = np.full((len(keys), len(ids), 2), np.nan, np.float32)
    for f, k in enumerate(keys):
        o = odo[k]; q = o["orientation"]; yaw = np.arctan2(2 * (q["w"] * q["z"] + q["x"] * q["y"]), 1 - 2 * (q["y"] ** 2 + q["z"] ** 2)); c, s = np.cos(yaw), np.sin(yaw)
        px, py = o["position"]["x"], o["position"]["y"]
        for b in lab[k]:
            if b["label_id"] in col:
                x, y = b["box"]["cx"], b["box"]["cy"]; P[f, col[b["label_id"]]] = (px + c * x - s * y, py + s * x + c * y)
    return P, ids


def build():
    names = sorted(p.stem for p in (J / "train_dataset/labels/labels_3d").glob("*.json"))
    L = {k: [] for k in ("rec", "track", "split", "target", "nb")}; stats = {}
    for r, name in enumerate(names):
        P, ids = load_scene(name); n = 0; rej = 0
        for f0 in range(0, len(P) - (OBS_F + PRED_F) + 1, STRIDE):
            win = P[f0:f0 + OBS_F + PRED_F]
            ok = ~np.isnan(win).any((0, 2))  # present in all 30 frames
            okobs = ~np.isnan(win[:OBS_F]).any((0, 2))
            for j in np.where(ok)[0]:
                tgt = win[:, j]
                if np.linalg.norm(tgt[5:] - tgt[:-5], axis=1).max() > MAX_SPEED: rej += 1; continue
                nbs = []
                for q in np.where(okobs)[0]:
                    if q == j: continue
                    d = float(np.linalg.norm(win[OBS_F - 1, q] - tgt[OBS_F - 1]))
                    if d <= RADIUS and np.linalg.norm(win[5:OBS_F, q] - win[:OBS_F - 5, q], axis=1).max() <= MAX_SPEED: nbs.append((d, q))
                nbs.sort()
                nb = np.full((N_NB, OBS_F, 2), np.nan, np.float32)
                for i, (_, q) in enumerate(nbs[:N_NB]): nb[i] = win[:OBS_F, q]
                L["rec"].append(r); L["track"].append(int(ids[j].split(":")[1])); L["split"].append("test" if name in HST_TEST else "train"); L["target"].append(tgt); L["nb"].append(nb); n += 1
        stats[name] = {"windows": n, "rejected_speed": rej, "split": "test" if name in HST_TEST else "train"}
        print(name, stats[name], flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "windows.npz", rec=np.array(L["rec"]), track=np.array(L["track"]), split=np.array(L["split"]), target=np.stack(L["target"]), nb_obs=np.stack(L["nb"]))
    sp = np.array(L["split"]); cfg = {"scenes": names, "hst_test_scenes": HST_TEST, "windows": int(len(sp)), "by_split": {s: int((sp == s).sum()) for s in ("test", "train")}, "stats": stats,
                                      "frame_rate_hz": 15 / SUB, "obs": OBS_F, "pred": PRED_F, "stride_s": STRIDE / 5}
    (OUT / "window_config.json").write_text(json.dumps(cfg, indent=1)); print(cfg["by_split"])


if __name__ == "__main__":
    build()
