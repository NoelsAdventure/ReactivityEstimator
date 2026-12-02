"""Download the 109 SCAND Spot bags this project uses (list + sizes + sha256 in scand_bags.txt) into datasets/scand/random_mdps/.
Source: the Hugging Face mirror franciszzj/SCAND (byte-identical to the Texas Data Repository release; checked by size for all 109 and by sha256
for a sample). Resumable: files already present with the right size are skipped.
Usage (from the repo root): uv run --with huggingface_hub python datasets/tools/download_scand.py [--recordings 67 101 ...] [--verify]
  --recordings  only these recording numbers (the trailing number of the bag name, e.g. ..._Nov_10_44.bag -> 44)
  --verify      also check sha256 of every file (slow: 280 GB)"""
import argparse, hashlib, sys
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "scand"; REPO = "franciszzj/SCAND"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recordings", type=int, nargs="*"); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    rows = [l.split() for l in (HERE / "scand_bags.txt").read_text().splitlines() if l and not l.startswith("#")]
    if a.recordings: rows = [r for r in rows if int(r[0][:-4].split("_")[-1]) in set(a.recordings)]
    print(f"{len(rows)} bags, {sum(int(r[1]) for r in rows) / 1e9:.1f} GB -> {OUT / 'random_mdps'}"); bad = []
    for i, (name, size, want) in enumerate(rows, 1):
        dst = OUT / "random_mdps" / name
        if not (dst.exists() and dst.stat().st_size == int(size)):
            print(f"[{i:3d}/{len(rows)}] get {name} ({int(size) / 1e9:.1f} GB)", flush=True)
            hf_hub_download(REPO, f"random_mdps/{name}", repo_type="dataset", local_dir=OUT)
        ok = dst.stat().st_size == int(size) and (not a.verify or sha256(dst) == want)
        if not ok: bad.append(name)
    print("done" if not bad else f"MISMATCH: {bad}")
    if bad: sys.exit(1)


if __name__ == "__main__":
    main()
