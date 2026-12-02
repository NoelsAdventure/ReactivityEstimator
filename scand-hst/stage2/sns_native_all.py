"""ALL annotated survey people (399, with q_robot_action votes) as test windows for the hybrid, partial tracks included. Source: the 60 raw SNS clips (survey positions, no SCAND matching). A person's missing raw steps stay missing: a window row
is valid only if every raw step it interpolates is observed (10 raw steps -> 20 rows, physical time linspace(0, 9*0.2569, 20)); nothing is filled. Robot rows are complete. Output stage2a/sns_native_all/{sns_test_v1.npz, people.csv}.
Online evaluation hides everything after step k (people AND the robot) with prefix_mask()."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, T
CLS_P = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4, "avoiding the robot": 0, "following the robot": 1, "overtaking the robot": 2, "yielding to the robot": 3, "not considering the robot": 4}
CLS = {"avoiding": 0, "following": 1, "overtaking": 2, "yielding to": 3, "not considering": 4}; RAW_DT = 0.2569
x = np.linspace(0, 9, T); i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, 9); w = (x - i0).astype(np.float32)


def rows_valid(ok):  # ok [10] raw-step observed -> [20] rows
    return ok[i0] & (ok[i1] | (w == 0))


def interp_pose(a):  # a [10,3] with NaN
    ok = np.isfinite(a).all(1); b = np.nan_to_num(a); xy = b[i0, :2] * (1 - w[:, None]) + b[i1, :2] * w[:, None]
    c = np.cos(b[i0, 2]) * (1 - w) + np.cos(b[i1, 2]) * w; s = np.sin(b[i0, 2]) * (1 - w) + np.sin(b[i1, 2]) * w
    out = np.concatenate([xy, np.arctan2(s, c)[:, None]], 1).astype(np.float32); v = rows_valid(ok); out[~v] = np.nan; return out, v


def fill_raw(a):
    """STARS-style completion for models that cannot mask (STARS): linear interpolation between observed raw steps, nearest observed value held before the first and after the last. Marked as filled; used ONLY for the filled comparison."""
    ok = np.isfinite(a).all(1); idx = np.where(ok)[0]; out = a.copy()
    for d in (0, 1): out[:, d] = np.interp(np.arange(10), idx, a[idx, d])
    c, s_ = np.interp(np.arange(10), idx, np.cos(a[idx, 2])), np.interp(np.arange(10), idx, np.sin(a[idx, 2])); out[:, 2] = np.arctan2(s_, c); return out


def build():
    from sns_verify_eval import SNS, clip_arrays  # needs torch (survey loader), so only the builder imports it
    clips = sorted(p.name for p in (SNS / "human_labels").iterdir() if (p / "common_answers.json").exists()); robots, wins, rows = [], [], []
    for c in clips:
        robot, people = clip_arrays(c); ca = json.loads((SNS / f"human_labels/{c}/common_answers.json").read_text()); ids = [i for i in sorted(people) if f"q_robot_action_p{i}" in ca and np.isfinite(people[i]).any()]
        if not ids: continue
        r_, _ = interp_pose(robot); robots.append(r_); ppl = []
        for k, i in enumerate(ids):
            pr = np.zeros(5, np.float32)
            for s_, p_ in zip(ca[f"q_robot_action_p{i}"], ca[f"q_robot_action_p{i}_probabilities"]): pr[CLS[s_]] = p_
            a, v = interp_pose(people[i]); af, _ = interp_pose(fill_raw(people[i])); ppl.append((a, v, af)); n_obs = int(np.isfinite(people[i]).all(1).sum())
            pa = np.zeros(5, np.float32)
            for s_, p_ in zip(ca.get(f"q_person_action_p{i}", []), ca.get(f"q_person_action_p{i}_probabilities", [])): pa[CLS_P[s_]] = p_
            rows.append({"person_action_label": int(pa.argmax()) if pa.any() else -1, **{f"pa{q}": float(pa[q]) for q in range(5)}, "clip": c, "recording": int(c.split("_")[0]), "person": i, "episode": len(robots) - 1, "slot": k, "label": int(pr.argmax()), "tie": int((pr == pr.max()).sum() > 1), "observed_raw_steps": n_obs, "first_step": int(np.where(np.isfinite(people[i]).all(1))[0][0])})
        wins.append(ppl)
    E, P = len(robots), 21; pos = np.full((E, P, T, 3), np.nan, np.float32); posf = np.full((E, P, T, 3), np.nan, np.float32); pvs = np.zeros((E, P, T), bool); pv = np.zeros((E, P), bool)
    for e, ppl in enumerate(wins):
        for k, (a, v, af) in enumerate(ppl): pos[e, k] = a; posf[e, k] = af; pvs[e, k] = v; pv[e, k] = True
    dst = OUT / "sns_native_all"; dst.mkdir(exist_ok=True); np.savez_compressed(dst / "sns_test_v1.npz", robot=np.nan_to_num(np.stack(robots)).astype(np.float32), pos=pos, person_valid=pv, pos_valid=pvs, t_s=np.tile(np.linspace(0, 9 * RAW_DT, T, dtype=np.float32), (E, 1)), episode=np.array(clips[:E]))
    base = dict(robot=np.nan_to_num(np.stack(robots)).astype(np.float32), person_valid=pv, t_s=np.tile(np.linspace(0, 9 * RAW_DT, T, dtype=np.float32), (E, 1)), episode=np.array(clips[:E]))
    np.savez_compressed(dst / "sns_test_filled.npz", pos=posf, pos_valid=np.repeat(pv[:, :, None], T, 2), **base)  # every row valid: gaps interpolated, ends held
    m = pd.DataFrame(rows); m.to_csv(dst / "people.csv", index=False)
    print("windows", E, "people", len(m), "| labels", np.bincount(m.label, minlength=5).tolist(), "| observed raw steps (people):", m.observed_raw_steps.value_counts().sort_index().to_dict())


def prefix_mask(st, k):
    """Copy of the window dict where only the first k raw steps exist (people and robot). k raw steps -> rows whose interpolation needs only steps < k."""
    out = dict(st); keep = np.zeros(T, bool); keep[:] = (i0 < k) & ((i1 < k) | (w == 0)); pvs = st["pos_valid"] & keep[None, None]; pos = np.where(pvs[..., None], st["pos"], np.nan)
    out.update(pos_valid=pvs, pos=pos, robot_valid=np.broadcast_to(keep, (len(st["robot"]), T)).copy()); return out


if __name__ == "__main__":
    build()
