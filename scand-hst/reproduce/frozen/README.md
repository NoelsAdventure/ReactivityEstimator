# Frozen intermediate files

Small derived files whose generating script was lost; shipped so the pipeline can still run end to end.

| File | Used by | What it is |
|---|---|---|
| `sns_box_link.csv` (399 survey people) | `stage2/timeline_link.py`, `stage2/timeline/timeline_extra.py` (timeline score + video only) | for each SocialNav-SUB survey person, the id (`truth`) of the YOLO12m + ByteTrack camera track in `v1_bulk/rec<N>/camera_people.parquet` that matches the survey's own box (plus LiDAR-link columns not used here) |

Caveat: the `truth` ids refer to the camera tracks of the original Stage 1 run. If your rebuilt `v1_bulk` tracks get different ids (GPU non-determinism in YOLO/ByteTrack), relink before trusting the timeline outputs; every other result is independent of this file. `04_stores.sh` copies it to `datasets/scand_stars_aligned/v1_stage2b/stage2b/`.
