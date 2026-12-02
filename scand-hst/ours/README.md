# Ours: person→robot "avoid" estimator

Given a person seen by the robot's camera for ~2–5 s, estimate whether they are **avoiding the robot**. Everything that is *our method* lives in this folder; the rest of `scand-hst/` is data preparation, baselines (STARS, Multi-Transmotion, forecast/ACI variants) and analyses.

```
 robot odometry ─┐
 person track    ├─► Hybrid encoder ──► latent (256) ─┐
 (positions)     ┘    (encoder/)                       ├─► classifier ──► P(avoid)
 body/head yaw ─────► visual cues (cues.py) ── 12 ────┘   (estimator.py)
                                                            ▲ trained on
 heuristic label "Ours" (labels.py) on 3,672 people ────────┘
```

## The three parts

**1. Hybrid encoder** (`encoder/`, trained by `train_encoder.py`). The Human Scene Transformer human backbone (pinned upstream `human-scene-transformer` f60bc7f, cut before mode induction; the step embedding uses measured elapsed time) plus a robot-context cross-attention, Gaussian μ/logσ² readouts and the STARS decoder and loss. Pretrained **without labels** on all STARS episodes (reconstruct the interaction edges), then frozen; the latent of a person is `[μ_robot | μ_person]`.

**2. Heuristic label "Ours"** (`labels.py`). `avoid = (A or B) and not veto`:
- **A, near pass:** if person and robot kept their velocities (from the first 10 window rows), they would pass within **1.75 m**, and the person is closing on the robot faster than **0.1 m/step**.
- **B, head-on:** walking (≥ 0.3 m/s) against the robot's direction (velocity cosine < −0.7) within **5 m** (last 0.8 s).
- **Veto:** body facing away from the robot (cosine < −0.5), no body observation, or walking the robot's way (cosine > 0.7).

It gives 887 avoid labels on the 3,672 camera-matched people (`heuristic_set_labels()`) and can also be applied directly as an estimator.

**3. Visual cues + estimator** (`cues.py`, `estimator.py`). 12 features of the body and head yaw relative to the bearing to the robot and to the walking direction (HMR 2.0 on our camera tracks; BlazePose on the survey frames), appended to the latent. A standardised, class-balanced logistic regression (C = 0.3) is trained on the rule-v3 + veto labels and outputs P(avoid).

## Using it

```bash
cd scand-hst
# 1. pretrain the encoder (TensorFlow env, one GPU job at a time; 3 seeds were used)
source stage2/env.sh; CUDA_VISIBLE_DEVICES=0 python ours/train_encoder.py --seed 0 --tag hybrid_release_m
# 2. embed the survey people with the frozen encoder (shared tool, also used for STARS; same env)
SNS_DIR=sns_native_all_filled python stage2/abl_embed.py hybrid hybrid_release_m_s0
# 3. labels, cues, estimator (scand-hst env)
source ~/venvs/scand-hst/bin/activate
```
```python
import ours                                   # puts stage2/ and src/ on sys.path
from ours import labels, cues, estimator
H = labels.heuristic_set_labels()              # y (rule-v3 + veto), ok mask, node index, body facing, counts
clf = estimator.fit(latent_train, cues_train, H["y"])
p_avoid = estimator.predict_proba(clf, latent_new, cues_new)
```

`labels.rule_v3_veto(near, speed, cos_v, dist, body_cos)` combines the parts for any data; `labels.survey_inputs(...)` computes them for SocialNav-SUB windows.

## Results (SocialNav-SUB survey, 399 people, 64 avoid)

| Estimator | F1 (avoid) |
|---|---|
| Heuristic rules (Ours), applied directly | 0.58 |
| **Hybrid + visual cues, trained on Ours labels** | **0.47 ± 0.05** (seeds 0–2) |
| STARS trained on survey labels (cross-validation) | 0.43 ± 0.02 |
| SocialNav-SUB public heuristic | 0.05 |

On the heuristic labels (5-fold recording-grouped CV, 3,672 people): Ours + visual cues 0.79, Ours 0.77, STARS 0.76, Multi-Transmotion 0.63.

Scripts that produce these numbers: `stage2/f1_distance_v3train_survey.py`, `stage2/f1_distance_survey_cv4.py`, `stage2/compare_encoders_heuristic.py` (`LABEL=v3veto`), `stage2/p2r/f1_distance_ours.py`, `stage2/latent/latent_p2r_v3_3x1.py`, `stage2/timeline_v3_score.py` (+ `stage2/timeline/timeline_video_v3.py`).

## Dependencies on the rest of the repo

`ours` reads the data stores through `stage2/common.py` and the camera tracks through `src/scand_hst/`; importing `ours` adds both to `sys.path`. The TensorFlow encoder needs `source stage2/env.sh` (HST on `PYTHONPATH`).
