#!/usr/bin/env bash
set -eo pipefail

cd /home/shizitong/data/LLAGA_BACKDOOR/LLaGA

set +u
source /home/shizitong/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
set -u

nohup python scripts/training.py \
  --gpus 5,6,7 \
  --reserve-mib 256 \
  --poll-sec 10 \
  > /tmp/training_node567.log 2>&1 < /dev/null &

echo $! > /tmp/training_node567.pid
echo "WORKER_PID=$(cat /tmp/training_node567.pid)"
echo "LOG=/tmp/training_node567.log"
