# datasets (not in git)

Only this file and `tools/` are tracked; everything else here is local data (about 290 GB). **Download everything with one command:**

```bash
bash datasets/tools/download_all.sh                    # sns stars scand hst (all sha256-checked)
RECORDINGS="44" bash datasets/tools/download_all.sh scand   # a single small SCAND bag for a trial
```

| Folder | Content | Source / script |
|---|---|---|
| `socialnav_sub/data/` | SocialNav-SUB: 60 clips, 399 surveyed people (front-view JPEGs, prompts with localized coordinates, human labels) | Hugging Face `michaelmunje/SocialNav-SUB` · `tools/download_socialnav_sub.py` |
| `stars_release/` | STARS authors' release: `combined_v1.h5`, `social_nav_eval_combined.h5`, `split_indices_final.pt`, `best_model_optuna.pt`, `dataset_split/{train,val,test}` (6,314 episode JSONs) | Google Drive (IDs from ut-amrl/stars `download_data.sh`) · `tools/download_stars_release.py` |
| `scand/random_mdps/` | the 109 SCAND Spot ROS bags used here (280 GB; list, sizes and sha256 in `tools/scand_bags.txt`) | Hugging Face mirror `franciszzj/SCAND` of the Texas Data Repository release (SCAND, arXiv 2203.15041, public domain) · `tools/download_scand.py` |
| `jrdb/hst_checkpoints/` | Human Scene Transformer JRDB checkpoints (`jrdb_no_keypoints` is used for the HST forecasts) | storage.googleapis.com/gresearch/human_scene_transformer/checkpoints.zip · `download_all.sh hst` |
| `scand_stars_aligned/` | everything our pipeline derives (≈10 GB): aligned episodes, camera/LiDAR people, visual cues, Stage 2 stores, latents, timeline windows | built by `scand-hst/reproduce/02…06` (see `REPRODUCE.md`) |
| `socialnav_sub_videos/` | optional videos rendered from SocialNav-SUB | `tools/make_socialnav_sub_video.py --direction robot\|person` |

Model weights are not stored here; `scand-hst/reproduce/download_weights.sh` fetches them (see `REPRODUCE.md`).
