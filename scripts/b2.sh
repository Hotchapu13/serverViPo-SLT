#!/usr/bin/env bash
# Launch once, or explicitly resume after investigating a stopped run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd)
ev="$(cd ../data/how2sign_evaluation && pwd)"
python="$(cd ../ViPo-SLT/vipo/bin && pwd)/python"
out="$ev/B2-20261223"
flags=()
case "${1:-status}" in
  start) [[ ! -e "$out" ]] || { echo "Existing output, check status"; exit 1; } ;;
  resume) [[ -f "$out/last.pt" && ! -e "$out/PAUSE" ]] || { echo "No checkpoint or PAUSE still present"; exit 1; }
          flags+=(--resume) ;;
  status) systemctl --user is-active h2s-b2 || true
          "$python" -B scripts/b2_status.py "$out"
          exit ;;
  pause) touch "$out/PAUSE"; exit ;;
  *) echo "Usage: bash scripts/b2.sh start|status|pause|resume"; exit 1 ;;
esac
systemd-run --user --collect --unit=h2s-b2 --working-directory="$root" \
  --property="StandardOutput=append:$ev/B2-20261223.log" --property=StandardError=inherit \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=OMP_NUM_THREADS=2 --setenv=USE_TF=0 \
  --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 --setenv=TOKENIZERS_PARALLELISM=false \
  "$python" -B -u train_b2.py \
  --gate "$ev/C2-50-20261223" --output "$out" "${flags[@]}"
