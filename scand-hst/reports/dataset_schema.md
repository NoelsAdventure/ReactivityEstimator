# Stage 1 pilot dataset schema (v0_pilot)

Root: `datasets/scand_stars_aligned/v0_pilot/`. Everything is a derivative; raw SCAND, STARS and SNS files are never modified. Rebuild: `python -m scand_hst.build --config configs/stage1.yaml --pilot` (cached stages reused; `--force` recomputes, and gives identical hashes on this machine).

| file | grain | notes |
|---|---|---|
| `episodes.parquet` | one row per STARS SNS train/val episode (3,052) and SNS clip (60) | ids, recording/segment/start frame, release split, source file + sha256, camera topic, `alignment_status` (`odom_unique`, `odom_ambiguous`, `not_attempted`), start odom idx, runner-up residual, exact bag ns of each row (int64), observation duration, resampling note. Only pilot/validation rows are aligned; the rest are `not_attempted`. |
| `labels.jsonl` | one row per (episode, person): 15,231 STARS + 399 SNS | `stars_released_action` and `stars_released_probs` verbatim (class order avoid, follow, overtake, yield, not_consider), `stars_released_is_soft`, `stars_released_direction` always unresolved. SNS rows carry `robot_to_person_action` / `person_to_robot_action` (votes, hard label, tied classes left null, question key). STARS rows leave both directional fields null. No SNS row is linked to a `stars_released_action` (the legacy eval graph-to-clip link is unreliable). |
| `person_frame_alignment.parquet` | (episode, person, frame) for the two pilot windows | bag ns, image file, robot-frame position and its provenance (interpolated between released rows for STARS), predicted pixel, `association_status` (`candidate` / `ambiguous` / `released_track_id`), assigned track, `track_present`, `pose_detected`, `head_valid`. |
| `features/<episode>.npz` | arrays `[person, frame, ...]` | `kp2d`, `kp3d` (BlazePose hip-centred metres, root-relative), `vis`, `box`, `box_conf`, masks `track_present`/`pose_detected`/`head_valid`, `head_yaw_camera`, `bag_ns`, `person_ids`. Missing values are NaN and the mask is False; a valid zero is never encoded as missing. |
| `h5_json_mapping.json` | per episode | agreement of `social_nav_v3.h5` and `socialnav_human_oracle_v3.h5` with the JSON release (ids, labels, trajectories, robot rows), plus the scene-level `combined_v1.h5` audit. |
| `association_<episode>.json` | per frame | detections, tracks and predicted positions behind the association. |
| `frames/<episode>/<bag_ns>.jpg` | raw bag JPEG bytes | not re-encoded. |
| `bag_cache/rec<N>.npz` | per recording | `/odom`, `/localization`, `/image_raw` times (float and exact int64 ns). |

## Conventions and limits
- `interpolated: true` in the STARS JSONs does not mean time resampling: the 20 rows are exact `/odom` samples at a 4-5 sample stride (about 3.8 Hz, about 5 s).
- STARS person trajectories are in the robot frame at the first row; they are transformed to each frame's robot frame via odom before projection.
- Camera model is ESTIMATED from SNS pairs (`reports/camera_calibration.json`); the bags contain no front-camera intrinsics or extrinsics.
- Head yaw is camera-frame, derived from BlazePose ear landmarks (HST indices 7/8); it is not eye gaze, not independent of the skeleton, and has no robot-frame version. Low-visibility (back-facing) ears are partly model-guessed.
- `combined_v1.h5` per-episode mapping is unresolved (scene attr only); `split_indices_final.pt` indexes `combined_v1.h5`, not `social_nav_v3.h5`.
