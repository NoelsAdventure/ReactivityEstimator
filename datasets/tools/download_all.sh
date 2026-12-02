#!/bin/bash
# Download every dataset the pipeline needs, into datasets/. Run from anywhere; needs `uv` (https://docs.astral.sh/uv/) and curl.
#   bash datasets/tools/download_all.sh                     # everything (about 285 GB, mostly SCAND bags)
#   bash datasets/tools/download_all.sh sns stars hst       # only some parts
#   RECORDINGS="44 67" bash datasets/tools/download_all.sh scand   # only some SCAND bags (recording numbers)
# Parts: sns (SocialNav-SUB, Hugging Face), stars (STARS release, Google Drive), scand (109 SCAND Spot bags, Hugging Face mirror),
#        hst (Human Scene Transformer JRDB checkpoints, Google storage). Every file is checked against the sha256 this project used.
set -euo pipefail
cd "$(dirname "$0")/../.."                         # repo root
PARTS=${*:-sns stars scand hst}
for part in $PARTS; do
  case $part in
    sns)   echo "== SocialNav-SUB"; uv run --with huggingface_hub python datasets/tools/download_socialnav_sub.py ;;
    stars) echo "== STARS release"; uv run --with gdown python datasets/tools/download_stars_release.py ;;
    scand) echo "== SCAND bags"; uv run --with huggingface_hub python datasets/tools/download_scand.py ${RECORDINGS:+--recordings $RECORDINGS} ;;
    hst)   echo "== HST checkpoints"
           D=datasets/jrdb/hst_checkpoints; mkdir -p $D
           if [ ! -f $D/checkpoints/jrdb_no_keypoints/ckpts/ckpt-30.index ]; then
             curl -L --fail -o $D/checkpoints.zip https://storage.googleapis.com/gresearch/human_scene_transformer/checkpoints.zip
             echo "e7d05bcf2b786b811f32500a0600b0c1394eb204731bdb817d85e6ffbc9199d1  $D/checkpoints.zip" | sha256sum -c -
             (cd $D && unzip -q -o checkpoints.zip)
           fi
           for c in jrdb jrdb_no_keypoints; do mkdir -p $D/${c}_local/params; cp -n $D/checkpoints/$c/params/operative_config.gin $D/${c}_local/params/; done
           echo "ok: $D" ;;
    *) echo "unknown part: $part (use sns stars scand hst)"; exit 1 ;;
  esac
done
echo "All requested downloads done. Next: bash scand-hst/reproduce/download_weights.sh"
