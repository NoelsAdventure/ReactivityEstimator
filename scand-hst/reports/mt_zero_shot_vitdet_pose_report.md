# Multi-Transmotion, ViTDet-H + HMR2 camera tracks: do visual cues help the future trajectory? (frozen, zero-shot)

Third run of the Task-1 protocol (10 obs + 20 pred at 5 fps, frozen `final_pre_train_ckpt`, 20 hypotheses). Source = ViTDet-H boxes + HMR2.0b positions and 3D joints from `v2_best`, camera only (no LiDAR, no fused tracks).

## Data
- `retrack_vitdet.py`: the old image-IoU ids were fragmented (167,488 ids; 3,131 continuous >= 5.8 s segments at <= 20 m). Detections are re-associated in the odom ground plane with past-only constant-velocity Kalman gating (chi2 2 dof, box-IoU tie-break, 0.6 s coast). Result: 5,543 continuous >= 5.8 s segments. Positions used by the model stay raw HMR2 (+0.22 m forward correction for the known offset, range <= 20 m, no smoothing).
- `build_windows_vit.py` -> `datasets/scand_stars_aligned/v1_mt_vit/`: 27,202 windows, 4,800 tracks, 99 recordings (train 19,948 / dev 3,932 / test 3,322); test = 681 tracks in 15 recordings. Same recording-level splits as the other runs. 1 s speed check <= 3 m/s dropped 3,018 candidates. Identity = re-tracked id (switches possible).
- Visual cue = HMR2 17 COCO 3D joints -> robot axes (x=z, y=-x, up=-y) -> odom axes with the heading at the row time, stored as mid-hip-relative offsets, mapped to unified joint ids 0,1,2,3,6,7,8,13,15,16,17,20,21,22,32,33,37 (paper Table 6; the other 22 ids, mostly spine/feet/hands, have no HMR2 counterpart; their tokens are removed with the same token-drop code the official forward uses for random spatial masking, but with a FIXED joint set chosen by us. The official forward never drops unavailable joints automatically: it turns NaN into zeros, and its drop is random). Axis orientation checked from data (nose 0.66 m above the hips, ankles 0.70 m below) and unit-tested.
- The paper does not state the unified 3D-pose frame/units (global or root-relative), so both a root-relative ("local") and a translation-including ("global") input were tested. Boxes and 2D pose were NOT used (zeros).
- `model_ext.forward_ext` = the official forward with a fixed joint mask instead of random token drop (see Verification).

## Verification (tests/test_mt_pose_preproc.py, test_mt_model_ext.py, test_mt_windows.py: 13 pass, 1 skip)
- Pose preprocessing vs the official code: our adapter output equals the official `batch_process_coords_eval` applied to the raw 30-frame joints tensor (real windows, target + 3 neighbours, real HMR2 pose, arbitrary future values), for BOTH conventions. Each pose joint token is its own history minus its own last observed value, `p_t - p_{t_last}`, computed AFTER building the local (mid-hip-relative) or global (pelvis position added) joint; the trajectory token is centred on the target's last observed position. The construction is not "subtract the pelvis from every joint": the local variant is the offset from the mid-hip at each frame, then the per-joint temporal subtraction.
- Joint selection vs the official forward: the official code (applymask=True) was run with torch.rand/randperm pinned so that it drops exactly the same joints; `forward_ext` output equals it (atol 1e-4) for the 17 available joints, pelvis only, and a random 9-joint subset, with non-zero pose input. The full-39 case equals the official applymask=False forward. Perturbing a kept joint changes the output; perturbing a dropped joint does not.
- Positional encodings and ordering: in the official forward the learned encodings are added to the flattened (frame, joint-id) token sequence BEFORE the drop, so each kept token keeps the encoding of its original frame and unified joint id; kept tokens stay frame-major / joint-minor, and the trajectory tokens come first, so output indexing and `last_obs` (= trajectory token of the last observed frame) are unaffected by the number of pose tokens. This is confirmed indirectly by the equality above, since the official code drops after encoding in the same way.
- Not verifiable here: that our HMR2 joint -> unified id assignment (paper Table 6, as read by a fetch agent) matches how the pretraining data indexed joints, and the unified 3D-pose frame/units; the training data and conversion code are not public in the repo. This is why both pose conventions were tested and why shuffled/rigid controls matter.

## Results (test, 3,322 windows, metres; oracle = best of 20 chosen with the ground truth)

| input mode | oracle minADE20 [95% CI, rec. bootstrap] | oracle minFDE20 | mean-of-20 ADE | oracle err @1/2/3/4 s |
|---|---|---|---|---|
| constant velocity (reference) | 1.098 [0.84, 1.34] (ADE) | 2.047 (FDE) | | |
| traj_only (39 zero pose tokens, as in Task 1) | 0.840 [0.751, 0.946] | 1.288 | 2.369 | 0.66 / 0.77 / 0.96 / 1.57 |
| zeros17 (17 zero joint tokens) | 0.840 | 1.293 | 2.368 | same |
| pelvis_local (1 zero token, closest to "no pose") | 0.830 | 1.266 | 2.325 | 0.64 / 0.77 / 0.95 / 1.55 |
| **pose_local** (real HMR2 pose, root-relative) | 0.656 [0.604, 0.723] | 0.930 | 1.797 | 0.55 / 0.62 / 0.73 / 1.14 |
| pose_local_shuf (pose from another window) | 0.660 | 0.924 | 1.814 | 0.56 / 0.62 / 0.73 / 1.15 |
| **pose_global** (real pose + translation) | 0.610 [0.544, 0.675] | 0.815 | 1.541 | 0.53 / 0.56 / 0.66 / 1.03 |
| pose_global_shuf (own translation, shuffled pose) | 0.610 | 0.813 | 1.534 | 0.53 / 0.57 / 0.66 / 1.02 |
| global_rigid (17 joints at the pelvis, no articulation) | 0.612 | 0.819 | 1.553 | 0.54 / 0.57 / 0.66 / 1.03 |
| pelvis_global (1 token = copy of the trajectory) | 0.611 | 0.835 | 1.669 | 0.52 / 0.58 / 0.67 / 1.06 |

Paired differences in oracle ADE on identical test windows (negative = first better; recording bootstrap CI):
- pose_local - traj_only: -0.184 [-0.264, -0.124], better on 75% of windows
- pose_local - pose_local_shuf: -0.004 [-0.014, +0.007] (50%)  -> no benefit from the person's own pose
- pose_global - global_rigid: -0.002 [-0.005, -0.000] (51%); pose_global - pose_global_shuf: -0.000 [-0.003, +0.002]
- global_rigid - traj_only: -0.228 [-0.341, -0.137]; pelvis_global - traj_only: -0.229
- pelvis_local - traj_only: -0.010 [-0.022, +0.002]

## Reading
1. Real pose does improve the oracle numbers over the trajectory-only input (0.84 -> 0.66 local, 0.61 global), but the controls show it is not the visual content: the same gain appears with pose from another person (shuffled), and with a rigid body that has no articulation. In global mode the whole gain is the translation: a single extra token containing a copy of the trajectory gives the same 0.61. These are input-format effects of the frozen model (it receives the motion a second time through pose tokens, or non-static pose tokens), not evidence that body pose or orientation carries forecasting information.
2. Local pose gain is not specific either (shuffled equals real, p ~ 0.5 per window). Why a non-zero but unrelated articulation helps over zeros is not explained here; likely the frozen model reads all-zero joint tokens as a static body. Not tested further.
3. Orientation: the body orientation inside HMR2 poses (rotated to odom) is not used by the frozen model beyond that effect; shuffled orientations are no worse.
4. Single-prediction value is still weak: mean-of-20 ADE 1.54-1.80 m vs constant velocity 1.10 m, so the heads remain unusable as a deployable single forecast (same as the LiDAR and YOLO runs).
5. Conclusion for the question asked: with this frozen model and these inputs, visual cues (HMR2 3D pose) do not help future trajectory prediction beyond what duplicating the trajectory does. A fine-tune with pose input (train recordings only) is the proper way to test whether pose carries information; not run.

## Latent space (`reports/mt_latent_2x2_classes.png`, `mt_latent_2x2_net4s.png`)
2 x 2: rows PCA / t-SNE; columns trajectory only vs trajectory + HMR2 pose (local). Latent = target person token after the social transformer at the last observed frame (128-D, observed inputs only), 3,322 test windows, standardised features, t-SNE perplexity 30 (PCA init, seed 0). Colours are track-geometry labels (straight 1,831; slow 711; stop 485; turn left 173; turn right 122), not human behaviour labels; the first figure colours by class, the second by 4 s net displacement.
- Neither latent separates the classes cleanly. With pose, the PCA shows a clearer gradient (stops sit on one side), and t-SNE forms a few small clusters; the trajectory-only latent is more diffuse.
- A recording-grouped 5-fold logistic probe on these labels gives balanced accuracy 0.419 (trajectory only) and 0.415 (with pose), chance 0.20: no difference. Given section "Reading", visible structure differences should not be attributed to visual content.
- Caveat: the labels use the future (stop = future net displacement < 1 m); the latent uses observed frames only.

## Limits
Frozen zero-shot only; 15 test recordings; GT = camera-estimated positions (HMR2 foot/depth, ~0.15 m agreement with SNS, ~0.3-0.6 m vs LiDAR, bias grows with range); 22 joints missing; 2D pose and boxes unused; unified 3D-pose convention assumed (both variants tested); behaviour labels (STARS/SNS) not attached to these windows.

## Reproduce
```
source ~/venvs/scand-hst/bin/activate; cd scand-hst; export PYTHONPATH=src
python -m scand_hst.mt.retrack_vitdet
python -m scand_hst.mt.build_windows_vit
CUDA_VISIBLE_DEVICES=1 python -m scand_hst.mt.eval_pose            # all modes; logs/mt_pose_eval.log
python -m scand_hst.mt.summarize_pose --latent-mode pose_local      # pose_eval/summary.json + figures
python -m pytest -q tests/test_mt_windows.py tests/test_mt_model_ext.py
```
Outputs: `datasets/scand_stars_aligned/v1_mt_vit/` (tracks per recording are in `v1_mt_vit/rec*/tracks.parquet`, windows, `pose_eval/*.npz` per-window errors and latents).
