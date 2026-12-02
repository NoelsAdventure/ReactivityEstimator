from pathlib import Path

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="michaelmunje/SocialNav-SUB",
    repo_type="dataset",
    local_dir=Path(__file__).resolve().parent.parent / "socialnav_sub" / "data",
)
