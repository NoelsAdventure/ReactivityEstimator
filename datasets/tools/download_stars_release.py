"""Download the STARS authors' release into datasets/stars_release/ (Google Drive IDs from ut-amrl/stars download_data.sh), verify sha256,
and unpack dataset_split/. Usage (from the repo root): uv run --with gdown python datasets/tools/download_stars_release.py"""
import hashlib, shutil, sys, zipfile
from pathlib import Path

import gdown

OUT = Path(__file__).resolve().parents[1] / "stars_release"
FILES = {  # name: (Google Drive id, sha256 of the file this project used)
    "combined_v1.h5": ("1EljmDHsf_m1Yxn9sGW53B5t0yGkfZPjI", "108497b820f1ce7b4ba6e4a193935bbe1c937f8f14aa702cad1503eb91236bd6"),
    "social_nav_eval_combined.h5": ("13q4wvD7khmwEYIfhI1D8971JoGi7gNy3", "16f0240784afc2357e29b254185aabc1b07a07737908942ae9b852d91d073831"),
    "split_indices_final.pt": ("1jL3gxXDlR9UBjowxZMhbucsfs7BV9B64", "27cf71c1449c949c4958c56e84f27aeedf852c3567722a0d1961ccbeade31ccf"),
    "best_model_optuna.pt": ("1fuX-a70Tc8jKPhK63Moc46JtxqwY1oTD", "1fbbcdf1ef304135b5d74c04afe7846fa53100e809ccac74230f92994ec9ca03"),
    "dataset_splits.zip": ("18CI8lNHGhcl6gBpHE31U_Su0f4bAR6m1", "c162cd661d733d54f865fc46f3116c3fa383a20b4b7a114d5fb49e8a311a1c41"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True); bad = []
    for name, (fid, want) in FILES.items():
        dst = OUT / name
        if name == "dataset_splits.zip" and (OUT / "dataset_split").is_dir():
            print(f"[skip] dataset_split/ already unpacked"); continue
        if not (dst.exists() and sha256(dst) == want):
            print(f"[get ] {name}"); gdown.download(id=fid, output=str(dst), quiet=False)
        got = sha256(dst); ok = got == want; print(f"[{'ok' if ok else 'BAD'}  ] {name} sha256 {got[:16]}"); bad += [] if ok else [name]
        if name == "dataset_splits.zip" and ok:
            with zipfile.ZipFile(dst) as z: z.extractall(OUT)
            shutil.rmtree(OUT / "__MACOSX", ignore_errors=True); dst.unlink(); print("[ok  ] unpacked dataset_split/ (train/val/test episode JSONs)")
    if bad: sys.exit(f"checksum mismatch: {bad} (Drive copy changed?)")


if __name__ == "__main__":
    main()
