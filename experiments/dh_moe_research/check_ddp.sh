#!/usr/bin/env bash
set -euo pipefail
cd /mnt/ojc/workplace2/dh_moe_research
RESEARCH_TRIAL="engineering_$(date -u +%Y%m%dT%H%M%S)"
export RESEARCH_GPUS=0,1,2,3,4,5,6,7
exec ./run.sh -m torch.distributed.run \
  --nnodes=1 --node_rank=0 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=29618 \
  code/train.py --config configs/shared_rank.json \
  --manifest researchdata/train.jsonl --ledger audit/engineering_ledger.jsonl \
  --trial "$RESEARCH_TRIAL" --init param_ckpt/uniform.pt --workers 0 --engineering \
  > "audit/${RESEARCH_TRIAL}.log" 2>&1
