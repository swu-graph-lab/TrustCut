#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU="${GPU:-0}"

# Single-dataset example:
#   CUDA_VISIBLE_DEVICES=0 python train.py --dataset cora
if [ "${#}" -gt 0 ]; then
  CUDA_VISIBLE_DEVICES="$GPU" python train.py --dataset "$1" --deviceid 0 "${@:2}"
  exit 0
fi

# Reproduce all 10 paper datasets (5 seeds: 5,6,7,8,9):
DATASETS=(
  cora
  citeseer
  acm
  photo
  computers
  texas
  cornell
  wisconsin
  chameleon
  squirrel
)

for ds in "${DATASETS[@]}"; do
  echo "=== Running TrustCut on ${ds} (GPU=${GPU}) ==="
  CUDA_VISIBLE_DEVICES="$GPU" python train.py --dataset "$ds" --deviceid 0
done
