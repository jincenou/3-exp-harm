#!/usr/bin/env bash
set -euo pipefail
cd /mnt/ojc/workplace2/diffusion_harmonizer
source ./cache-env.sh
exec >> logs/download.log 2>&1
date -u
exec /mnt/ojc/miniconda3/bin/python -u download.py
