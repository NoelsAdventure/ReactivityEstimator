# datasets (not in git)

Only this file and `tools/` are tracked; everything else here is local data (about 348 GB).

| Folder | Content | How to get it |
|---|---|---|
| `scand/` | SCAND Spot ROS bags (`random_mdps/*.bag`, 109 files, 280 GB). Do not copy or scan casually. | Texas Data Repository (SCAND, arXiv 2203.15041) |
| `socialnav_sub/` | Clone of LARG/SocialNavSUB; `data/` holds the Hugging Face download (60 clips, 399 surveyed people) | `uv run --with huggingface_hub datasets/tools/download_socialnav_sub.py` |
| `socialnav_sub_videos/` | Videos rendered from SocialNav-SUB with boxes and action labels | `datasets/tools/make_socialnav_sub_video.py --direction robot\|person` (usage in its docstring) |
| `stars_release/` | The STARS authors' bundle: `dataset_split/`, HDF5 files, split indices, pretrained checkpoint | from the STARS authors; `stars/data` symlinks here |
| `scand_stars_aligned/` | Everything our pipeline derives (aligned episodes, camera/LiDAR tracks, Stage 2 stores, latents, timeline windows) | built by `scand-hst` (Stage 1: `python -m scand_hst.build`; later stages: see `scand-hst/README.md`) |
| `jrdb/` | JRDB, used only for HST replication checks | JRDB website (registration) |
| `_leftovers/` | Stale downloads | safe to delete |

Dataset tools run from the workspace root with `uv run --with ...` (usage in each script's docstring).
