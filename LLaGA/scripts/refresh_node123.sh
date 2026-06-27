#!/usr/bin/env bash
set -eo pipefail

cd /home/shizitong/data/LLAGA_BACKDOOR/LLaGA

set +u
source /home/shizitong/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

nohup python scripts/refresh_runner_fill.py \
  --gpus 1,2,3 \
  --reserve-mib 256 \
  --chunk-mib 256 \
  --poll-sec 10 \
  > /tmp/refresh_node123.log 2>&1 < /dev/null &

echo $! > /tmp/refresh_node123.pid
echo "WORKER_PID=$(cat /tmp/refresh_node123.pid)"
echo "LOG=/tmp/refresh_node123.log"
