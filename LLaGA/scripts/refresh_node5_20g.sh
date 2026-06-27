#!/usr/bin/env bash
set -eo pipefail

cd /home/shizitong/data/LLAGA_BACKDOOR/LLaGA

set +u
source /home/shizitong/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

nohup python scripts/refresh_runner.py \
  --gpus 5 \
  --target-mib 20000 \
  --chunk-mib 256 \
  --poll-sec 30 \
  > /tmp/refresh_node5_20g.log 2>&1 < /dev/null &

echo $! > /tmp/refresh_node5_20g.pid
echo "WORKER_PID=$(cat /tmp/refresh_node5_20g.pid)"
echo "LOG=/tmp/refresh_node5_20g.log"
