#!/bin/bash
# Step 2: Stage 1 - align SCAND with STARS / SocialNav-SUB, camera people (YOLO12m + ByteTrack + BlazePose/YuNet), LiDAR people (VoxelNeXt), matching.
# Outputs: datasets/scand_stars_aligned/{v0_pilot, v1_bulk, v1_match}. GPU: bulk and lidar_det (one job at a time). Camera calibration JSONs come from git (reports/).
source "$(dirname "$0")/_common.sh"
for r in $(recs); do step "bag_cache_$r" s1 python -m scand_hst.bag_cache --recording "$r"; done
step sns_features   s1 python -m scand_hst.sns_video --no-render          # BlazePose on the released SocialNav-SUB frames -> v0_pilot/sns_all
for r in $(recs); do step "bulk_$r"      s1    python -m scand_hst.bulk --recording "$r" --gpu 0; done
for r in $(recs); do step "lidar_det_$r" cpenv python -m scand_hst.lidar_det --recording "$r" --gpu 0; done
step lidar_tracks    s1 python -m scand_hst.tracks --workers 16
step stars_align_all s1 python -m scand_hst.stars_align_all --workers 16
step validate_sns    s1 python -m scand_hst.validate_sns
step match_stars     s1 python -m scand_hst.match_stars --workers 16
step export_matches  s1 python -m scand_hst.export_matches
echo "Stage 1 done. Next: bash scand-hst/reproduce/03_visual_cues.sh"
