# social-nav workspace

One folder per paper, one shared folder per dataset. Papers read datasets through paths or symlinks; they do not own the raw data.

```
social-nav/
  datasets/
    scand/                 SCAND Spot ROS bags (random_mdps/*.bag, 109 files, 280 GB)
    socialnav_sub/         clone of LARG/SocialNavSUB; its data/ holds the Hugging Face download
    socialnav_sub_videos/  videos rendered from SocialNav-SUB with boxes and action labels
    stars_release/         the STARS authors' bundle: dataset_split/, HDF5 files, split_indices, pretrained checkpoint
    tools/                 dataset scripts (download, video rendering)
    _leftovers/            stale files from earlier downloads, safe to delete
  stars/                   STARS paper code (git repo). stars/data -> ../datasets/stars_release
  human-scene-transformer/ Google's HST trajectory predictor (git clone)
```

- Adding a paper: clone it as a sibling of `stars/`, then point its data path at `datasets/<name>`.
- Adding a dataset: make `datasets/<name>/` and put its download and conversion scripts in `datasets/tools/`.
- Docker: `stars/container` mounts `stars/data` as `/data`. Docker follows the `data` symlink, so only `stars_release` is visible in the container. Raw SCAND and SocialNav-SUB are not mounted.

- `scand-hst/` is the SCAND + HST + STARS method (plan in `plan/`). Stage 1 code builds the aligned dataset; its Python env is `~/venvs/scand-hst` (run with `PYTHONPATH=src`). Derived data goes to `datasets/scand_stars_aligned/<version>/`, with reports in `scand-hst/reports/`.
