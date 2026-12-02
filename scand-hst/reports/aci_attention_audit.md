# ACI-weighted forecast attention: audit (step 1 of the handoff)

Date: 2026-11-24. Audit only; no code was changed and no experiments were run.

## Existing observed + forecast models

| Item | STARS + forecast (`stars_fc_s0`) | Hybrid + forecast (`hybrid_fc_s0`) |
|---|---|---|
| Store | `datasets/scand_stars_aligned/v1_stage2_fc/stage2_v1.npz` (built by `stage2/hst_forecast_store.py` + `hst_forecast_assemble.py`) | same |
| Combination | **temporal concatenation**: 20 observed rows + 12 forecast rows = T 32 (`pos` [3052, 21, 32, 3]); forecast rows at t_last + k/3 s, k = 1..12 (0.33–4 s) | same |
| Forecaster | zero-shot HST `jrdb_no_keypoints` ckpt-30, most likely mode; input = last 2 s of observed rows; robot future = constant velocity (assumption) | same |
| Training script | `stage2/stars_run.py` with `S2_STORE`, `S2_T=32`, `S2_OUT` | `ours/train_encoder.py` / `ours/encoder/model.py` |
| Encoder | repo `stars/src/models/unified_gnn_vae_v1.py`; the SNSB edge encoder is swapped for `TemporalEdgeEncoder(256, T, 4 heads, 5 layers, ff 512, dropout 0)` | HST backbone (`ours.encoder.backbone.HumanBackbone`): feature attention, then 2 full agent×time self-attention blocks (`attention.SelfAttnTransformerLayer`, `flatten=True`), then robot cross-attention, then a masked temporal mean |
| Tokens | one token per (pairwise edge, time step), 8 channels of relative SE(2) features; learned `pos_embed` [1, T, 256] | one token per (agent, time step); elapsed-time embedding |
| Attention mask | **none**: `nn.TransformerEncoder` is called with no mask; pooling is a plain `mean(dim=1)` over all 32 steps | HST `mask_style="has_historic_data"` (key mask over flattened agent×time) |
| Edges | robot→person, person→robot, person→person; every person-person pair | — (pairwise targets only in the decoder loss) |
| Self-supervised target | edge reconstruction MSE over all 32 rows (forecast rows are also reconstructed), weights 3/3/0.5, + β·KL (β ramps 0→0.1 over 50 epochs) | STARS edge loss + KL, same β schedule |
| Labels in pretraining | none (uniform episode sampling) | none |
| Checkpoint selection | dev reconstruction+KL loss, patience 20 after epoch 50 | same protocol |
| Latents | posterior means `[robot | person]`, 256-d | same layout |
| Splits | `episodes.parquet` `controlled_split`: train 2,091 episodes / 53 recordings, dev 482 / 13, test 479 / 12 | same |
| Stage B | balanced logistic probe on frozen latents (`abl_probe.py`, `all399_eval.py`); robot→person = 5 STARS classes, person→robot = rule-v2 | same |
| Runs | seed 0 only; 300 epochs, best dev loss 0.242 | seed 0 only; 251 epochs, best dev loss 0.315 |

**Insertion points.**
- STARS: inside `TemporalEdgeEncoder`, as an additive float key mask, shape [E, 32] → [E·heads, 32, 32], passed to each `TransformerEncoderLayer`. It goes before the `mean` pooling. Message passing and the Gaussian heads are unchanged. Observed and forecast steps are separate tokens, so no change to the tokenization is needed.
- Hybrid: inside the two flattened agent×time `SelfAttnTransformerLayer` blocks. Keras `MultiHeadAttention` has no additive-bias argument, so a subclass has to add the bias to the logits before the softmax.

## Causal ACI radii: what exists and what is missing

| Record | Forecast | Horizons | Recordings | Usable for the gate? |
|---|---|---|---|---|
| `v1_mt/traj_aci_forecasts.npz` | HST on SCAND LiDAR tracks | 1, 2, 4 s | dev 18, test 18 (matches store dev 13 / test 12) | no: it has **no store-train recordings** and only 3 of the 12 horizons, and it covers different input tracks |
| `v1_stage2/traj_aci_stars_forecasts.npz` | HST on store tracks, issued at row 9 | 1, 2, 2.67 s | all splits, 15,231 people | partly: it is the same forecaster on the same tracks, but it is not the 12-row forecast issued at row 19 |

**Blocker.** The gated tokens are forecasts issued at the end of each 20-row (about 5 s) episode for 0.33–4 s ahead. The store holds no measurement after the episode ends. Within an episode, a forecast with 2 s of history can be scored at most about 3 s ahead. Horizons of 3.33–4 s (k = 10–12) therefore have **no in-store errors anywhere**. A causal ACI radius for them must come from another error stream, or from a documented extrapolation.

**Scientific caveat.** ACI gives one radius per group (pooled, distance bin or label) per recording-time, not per person. Within one horizon the radius barely changes: it is flat with distance (0.53–0.81 m on STARS). The horizon itself is already encoded by `pos_embed`. The gate may therefore act almost like a constant per-horizon penalty. That makes the constant-penalty control essential, and the expected per-example effect is small.

## Compute

The full sweep is: 5 q0 values × 3 seeds × 2 architectures, plus the ungated baseline at 3 seeds, plus the constant-penalty control. That is about 40 pretrainings of 250–300 epochs each, run one at a time on GPUs 0–2 and never on GPU3. The existing fc runs have seed 0 only, so the ungated baseline also needs seeds 1 and 2.

## Decision (2026-11-24): radius source = continuous SCAND camera tracks with HMR2 positions

The user chose camera detections with HMR2 positions. They come from the continuous recording, so the 5 s episode end no longer limits scoring.

- `stage2/camhmr_windows.py` → `v1_stage2/camhmr_aci/windows.npz`.
  - Identity: v1 ByteTrack id. Position: the v2_best ViTDet-H + HMR2 box on the same image (IoU ≥ 0.5), plus 0.22 m forward, in odom coordinates.
  - All 78 STARS recordings.
  - A forecast is issued every 1 s from 2 s of history, at the 12 store horizons (k/3 s).
  - 45,470 windows: train 31,469, dev 7,404, test 6,597.
  - Tracks are short (v1 median 1.2 s), so the 4 s horizon is scored for only 18,274 forecasts.
- `stage2/camhmr_hst_export.py` → `forecasts.npz`.
  - Same zero-shot HST checkpoint and most-likely-mode rule as the forecast store.
  - Median error rises from 0.18 m at 0.33 s to 1.39 m at 4 s.
- `stage2/camhmr_aci_radii.py` → `v1_stage2_fc/aci_radii.npz` and `reports/camhmr_aci_summary.json`.
  - Causal quantile-tracking ACI with a 90% target, per horizon; reset per recording; delayed feedback.
  - Starting radii from store-TRAIN recordings; γ chosen on DEV; TEST only replayed.
  - Test coverage: pooled 90.4–91.7%, by-distance 86.6–88.7% across horizons.
  - Distance groups 0–3, 3–5, 5–8, 8–20 and 20+ m. The 20+ group's radius is about 22 m, because HST fails there.
  - Store lookup: the recording's state at the store's last observed row (row 19), using only feedback that had arrived by then.
  - 15,231 store people. Cold-start (no feedback yet): pooled 3.4%, by-distance 15%. Cold-start people get the calibration radius.
- Mechanism checks: `stage2/aci/aci_attn_check.py`, 17 of 17 pass. These cover:
  - the disabled path being identical to the original;
  - q = 0 matching ungated attention to 5e-7;
  - q = q0 adding exactly −log 2;
  - a raised radius lowering that key's weight;
  - finite gradients at a radius of 1e4.
- Gate code:
  - `stage2/aci_attn.py`, the bias utility, gated `TemporalEdgeEncoder` and edge mapping;
  - `stage2/stars_run.py --aci {none,dist,pooled,const} --q0-factor F`.
  - q_ref (by-distance, train, edge mapping) = 3.154 m.
- Evaluation: `stage2/aci_attn_eval.py`.
  - `--dev` chooses the probe epoch on held-out train recordings and scores DEV; this is the q0 selection.
  - `--test` uses the existing protocol.
  - Primary metric, predeclared: person→robot macro-F1 (rule-v2). Tie-breaker: dev cross-entropy.
- Finding on the trained `stars_fc_s0` (no bias), first layer, person→person edges: 65% of attention mass falls on the 12 forecast keys, about 3× more per key than on observed keys.
