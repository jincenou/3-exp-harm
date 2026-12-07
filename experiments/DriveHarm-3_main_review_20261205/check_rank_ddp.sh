#!/usr/bin/env bash
set -euo pipefail
cd /mnt/ojc/workplace2/DriveHarm-3_main_review_20261205
export DH_RANK_GPUS=0,1,2,3,4,5,6,7
export DH_RANK_JOB_NAME=dh_rank_ddp_check
RANK_ARGS=(-m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29628 --module harmonizer_rank.train \
  --config harmonizer_rank/configs/rank.json --manifest runs/rank_20261205/data/train.jsonl \
  --ledger runs/rank_20261205/audit/engineering_ledger.jsonl --trial engineering_rank \
  --init /mnt/ojc/workplace2/dh_scene/runs/G_continue/final.pt --workers 0 --engineering)
bash run_rank.sh "${RANK_ARGS[@]}" --max-updates 2
bash run_rank.sh "${RANK_ARGS[@]}" --resume
python -m harmonizer_rank.audit_ddp
