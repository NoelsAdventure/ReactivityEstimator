"""Extract, for every SNS clip step, the SCAND bag frame (/image_raw/compressed nearest to the step's bag time, raw JPEG bytes written unchanged) to reports/sns_det/bagframes/<clip>/<step>.jpg
and compare it with the SNS JPEG of the same step (decoded pixel MSE, size). Output: reports/sns_det/bagframes/match.csv. Usage: python -m scand_hst.sns_det_bagframes"""
import csv
import numpy as np, pandas as pd, cv2
from rosbags.highlevel import AnyReader
from .bag_inventory import BAG_DIR, recording_number
from .sns_det_refs import OUT, frame_path, DATA

B = OUT.parents[2] / "datasets/scand_stars_aligned/v0_pilot/sns_all/rows"
if __name__ == "__main__":
    clips = sorted(p.name for p in (DATA / "prompts").iterdir() if (p / f"{p.name}_localized_obj_coords.json").exists()); by = {}
    for c in clips: by.setdefault(int(c.split("_")[0]), []).append(c)
    rows = []; (OUT / "bagframes").mkdir(exist_ok=True)
    for rec, cl in sorted(by.items()):
        bag = next(p for p in BAG_DIR.glob("*.bag") if recording_number(p) == rec); want = {}
        for c in cl:
            t = np.sort(pd.read_parquet(B / f"{c}.parquet").bag_ns.unique()).astype(np.int64); assert len(t) == 10, (c, len(t)); want[c] = t
        lo = min(t.min() for t in want.values()) - 1_500_000_000; hi = max(t.max() for t in want.values()) + 1_500_000_000; ts = []; raws = []
        with AnyReader([bag]) as r:
            conns = [x for x in r.connections if x.topic == "/image_raw/compressed"]
            for cn, t, raw in r.messages(connections=conns, start=int(lo), stop=int(hi)):
                m = r.deserialize(raw, cn.msgtype); ts.append(int(t)); raws.append(bytes(m.data))
        ts = np.array(ts); small = None
        for c in cl:
            (OUT / "bagframes" / c).mkdir(exist_ok=True)
            small = [cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 1), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) for b in raws] if c == cl[0] else small
            for s, t in enumerate(want[c]):
                a = cv2.imread(str(frame_path(c, s))); a_s = cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                lo_j = int(np.searchsorted(ts, t - 1_500_000_000)); hi_j = int(np.searchsorted(ts, t + 1_500_000_000)); js = np.arange(lo_j, hi_j)
                j = int(js[np.argmin([((small[k] - a_s) ** 2).mean() for k in js])]); b = raws[j]; (OUT / "bagframes" / c / f"{s}.jpg").write_bytes(b)
                d = cv2.imdecode(np.frombuffer(b, np.uint8), 1).astype(np.float32); mse = float(((a.astype(np.float32) - d) ** 2).mean()) if a.shape == d.shape else np.nan
                rows.append(dict(clip=c, step=s, dt_ms=(ts[j] - t) / 1e6, mse=mse, bag_shape=str(d.shape), bag_kb=len(b) // 1024, sns_kb=frame_path(c, s).stat().st_size // 1024))
        print("rec", rec, "clips", len(cl), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bagframes/match.csv", index=False)
    d = pd.DataFrame(rows); print(d[["dt_ms", "mse", "bag_kb", "sns_kb"]].describe().round(2).to_string()); print("shapes", d.bag_shape.value_counts().to_dict())
