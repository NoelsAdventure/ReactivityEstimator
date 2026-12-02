#!/bin/bash
# Run the STARS 2A seeds only after every other heavy training has finished (one heavy job at a time).
while pgrep -f "abl_mp_seq.sh|chain_hybrid_2a.sh" >/dev/null; do sleep 15; done
cd "$(dirname "$0")/../.."; GPU=1 bash stage2/kick_stars_2a.sh
