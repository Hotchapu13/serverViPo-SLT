#!/usr/bin/env bash
# Launch once, or explicitly resume after investigating a stopped run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd)
ev="$(cd ../data/how2sign_evaluation && pwd)"
python="$(cd ../ViPo-SLT/vipo/bin && pwd)/python"
out="$ev/B1-20261223"
flags=()
case "${1:-status}" in
  start) [[ ! -e "$out" ]] || { echo "Existing output, check status"; exit 1; } ;;
  resume) [[ -f "$out/last.pt" && ! -e "$out/PAUSE" ]] || { echo "No checkpoint or PAUSE still present"; exit 1; }
          flags+=(--resume) ;;
  status) systemctl --user is-active h2s-b1 || true
          tail -n 3 "$out/events.jsonl"
          exit ;;
  pause) touch "$out/PAUSE"; exit ;;
  *) echo "Usage: bash scripts/b1.sh start|status|pause|resume"; exit 1 ;;
esac
systemd-run --user --collect --unit=h2s-b1 --working-directory="$root" \
  --property="StandardOutput=append:$ev/B1-20261223.log" --property=StandardError=inherit \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=OMP_NUM_THREADS=2 --setenv=USE_TF=0 \
  --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 --setenv=TOKENIZERS_PARALLELISM=false \
  "$python" -B -u train_how2sign.py \
  --gate "$ev/C1-20261223" --output "$out" "${flags[@]}"
