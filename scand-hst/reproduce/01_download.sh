#!/bin/bash
# Step 1: raw data (SocialNav-SUB, STARS release, 109 SCAND bags, HST checkpoints) and third-party weights. ~290 GB.
#   RECORDINGS="44 67" bash 01_download.sh   -> only those SCAND bags (for a quick trial)
#   SMPL_PKL=/path/to/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl bash 01_download.sh   -> also installs the SMPL model (registration needed)
source "$(dirname "$0")/_common.sh"
bash "$ROOT/datasets/tools/download_all.sh"
bash "$SCAND/reproduce/download_weights.sh"
