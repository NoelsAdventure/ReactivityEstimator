"""Inventory of SCAND LiDAR Kalman tracks as a source for 2 s obs + 4 s pred windows.

Only rows with source == 'observed' count as measurements; 'predicted' (Kalman coast) rows are never used as
ground truth. A track is split into continuous observed segments wherever consecutive observed rows are more
than MAX_GAP_S apart. Windows (obs+pred) must lie inside one segment.

Run:  PYTHONPATH=src python -m scand_hst.mt.inventory [--out reports/mt_inventory.md]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
UNI = ROOT.parent / "datasets" / "scand_stars_aligned" / "v1_unified"
MAX_GAP_S = 0.4
PROTOCOLS = {"2+4": 6.0, "2+3": 5.0, "2+2": 4.0}
STRIDE_S = 1.0


def segments(t: np.ndarray, max_gap: float = MAX_GAP_S):
    """Index ranges [i0, i1] of continuous observed runs in a sorted time array (seconds)."""
    brk = np.where(np.diff(t) > max_gap)[0]
    starts = np.r_[0, brk + 1]
    ends = np.r_[brk, len(t) - 1]
    return list(zip(starts, ends))


def rec_stats(rec_dir: Path) -> dict:
    d = pd.read_parquet(rec_dir / "lidar_kf_states.parquet")
    n_all = len(d)
    obs = d[d.source == "observed"].sort_values(["kf_track", "t_ns"])
    out = {"rec": int(rec_dir.name[3:]), "rows": n_all, "rows_observed": len(obs),
           "tracks": int(d.kf_track.nunique()), "tracks_confirmed_final": int(d[d.confirmed_final].kf_track.nunique()),
           "seg_dur": [], "win": {k: 0 for k in PROTOCOLS}, "win_tracks": {k: set() for k in PROTOCOLS},
           "net4": [], "path4": []}
    for tid, g in obs.groupby("kf_track"):
        if not g.confirmed_final.iloc[0]:
            continue
        t = g.t_ns.to_numpy() * 1e-9
        xy = g[["x_odom", "y_odom"]].to_numpy()
        for i0, i1 in segments(t):
            dur = t[i1] - t[i0]
            out["seg_dur"].append(dur)
            for k, need in PROTOCOLS.items():
                if dur >= need:
                    n = int((dur - need) // STRIDE_S) + 1
                    out["win"][k] += n
                    out["win_tracks"][k].add(int(tid))
            if dur >= 6.0:  # displacement of the 4 s future of the first 2+4 window, descriptive only
                ts = t[i0] + 2.0
                te = ts + 4.0
                seg_t, seg_xy = t[i0:i1 + 1], xy[i0:i1 + 1]
                grid = np.arange(ts, te + 1e-6, 0.2)
                gx = np.interp(grid, seg_t, seg_xy[:, 0]); gy = np.interp(grid, seg_t, seg_xy[:, 1])
                out["net4"].append(float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0])))
                out["path4"].append(float(np.hypot(np.diff(gx), np.diff(gy)).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "mt_inventory.md"))
    ap.add_argument("--json", default=str(ROOT.parent / "datasets" / "scand_stars_aligned" / "v1_mt" / "inventory.json"))
    a = ap.parse_args()
    recs = sorted(UNI.glob("rec*"), key=lambda p: int(p.name[3:]))
    rows = [rec_stats(r) for r in recs]
    seg = np.concatenate([r["seg_dur"] for r in rows if r["seg_dur"]])
    net4 = np.concatenate([r["net4"] for r in rows if r["net4"]])
    path4 = np.concatenate([r["path4"] for r in rows if r["path4"]])
    per_rec = pd.DataFrame([{"rec": r["rec"], "tracks": r["tracks"], "observed_frac": r["rows_observed"] / r["rows"],
                             **{f"win_{k}": r["win"][k] for k in PROTOCOLS}} for r in rows])
    summ = {
        "recordings": len(rows), "tracks_total": int(sum(r["tracks"] for r in rows)),
        "tracks_confirmed_final": int(sum(r["tracks_confirmed_final"] for r in rows)),
        "observed_row_frac": float(sum(r["rows_observed"] for r in rows) / sum(r["rows"] for r in rows)),
        "segments": int(len(seg)), "segment_dur_quantiles_s": {q: float(np.quantile(seg, q)) for q in (.25, .5, .75, .9, .99)},
        "windows": {k: int(sum(r["win"][k] for r in rows)) for k in PROTOCOLS},
        "tracks_with_window": {k: int(sum(len(r["win_tracks"][k]) for r in rows)) for k in PROTOCOLS},
        "recs_with_window": {k: int((per_rec[f"win_{k}"] > 0).sum()) for k in PROTOCOLS},
        "net4_quantiles_m": {q: float(np.quantile(net4, q)) for q in (.1, .25, .5, .75, .9)},
        "path4_quantiles_m": {q: float(np.quantile(path4, q)) for q in (.1, .25, .5, .75, .9)},
        "frac_net4_lt_0.5m": float((net4 < 0.5).mean()),
        "params": {"max_gap_s": MAX_GAP_S, "stride_s": STRIDE_S},
    }
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(summ, indent=1))
    per_rec.to_csv(Path(a.json).with_name("inventory_per_rec.csv"), index=False)
    md = ["# MT inventory: SCAND LiDAR Kalman tracks (observed rows only)", "",
          f"Observed segments split at gaps > {MAX_GAP_S} s; only `confirmed_final` tracks; windows at {STRIDE_S} s stride.", "",
          "```json", json.dumps(summ, indent=1), "```", ""]
    Path(a.out).write_text("\n".join(md))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
