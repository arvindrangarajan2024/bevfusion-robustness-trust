#!/usr/bin/env bash
# Fetch upstream BEVFusion at a pinned commit into third_party/ (git-ignored) and install it.
# Run from the repo root on the Ubuntu 22.04 + CUDA machine.
set -euo pipefail

BEVFUSION_REPO="https://github.com/mit-han-lab/bevfusion.git"
# Pin to a known commit so all three of us run identical model code.
# Update this deliberately, never by accident.
BEVFUSION_COMMIT="${BEVFUSION_COMMIT:-main}"   # TODO(Arvind): replace with the exact commit used for the Week 2 mAP/NDS reproduction

cd "$(dirname "$0")/.."
mkdir -p third_party data checkpoints rosbags results

if [ ! -d third_party/bevfusion ]; then
  git clone "$BEVFUSION_REPO" third_party/bevfusion
fi
git -C third_party/bevfusion fetch --quiet origin
git -C third_party/bevfusion checkout --quiet "$BEVFUSION_COMMIT"
echo "BEVFusion at $(git -C third_party/bevfusion rev-parse --short HEAD)"

pip install -r requirements.txt
echo
echo "Next: follow third_party/bevfusion/README.md to install torch/mmcv/mmdet3d for your CUDA version,"
echo "then run:  cd third_party/bevfusion && python setup.py develop"
