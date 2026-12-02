#!/bin/bash
# Download OUR trained checkpoints (GitHub release checkpoints-v1, ~245 MB) instead of running 05_train.sh, verify sha256 and unpack them into
# the run folders that 06_embed.sh / 07_results.sh read. With these, 07_results.sh reproduces the committed numbers exactly.
source "$(dirname "$0")/_common.sh"
uv run --quiet python - "$ROOT" <<'PY'
import hashlib, json, sys, tarfile, urllib.request
from pathlib import Path
root = Path(sys.argv[1]); cfg = json.loads((root / "scand-hst/reproduce/checkpoints.json").read_text()); tmp = root / "scand-hst/logs/reproduce/checkpoints"; tmp.mkdir(parents=True, exist_ok=True)
for name, a in cfg["assets"].items():
    f = tmp / name
    if not (f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == a["sha256"]):
        print("[get ]", name); urllib.request.urlretrieve(f"{cfg['release']}/{name}", f)
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != a["sha256"]: sys.exit(f"checksum mismatch for {name}")
    dst = root / a["unpack_to"]; dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(f) as t: t.extractall(dst)
    print("[ok  ]", name, "->", a["unpack_to"], "|", a["contents"])
PY
touch "$LOGD/done/get_checkpoints"
echo "Checkpoints in place. Next: bash scand-hst/reproduce/06_embed.sh && bash scand-hst/reproduce/07_results.sh"
