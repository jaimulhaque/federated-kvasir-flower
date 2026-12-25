#!/bin/bash
# usage: ./run_trial.sh <fedavg|scoring> <rounds> <epochs> [topk] [clients]
cd "$(dirname "$0")"
STRAT=${1:-fedavg}; ROUNDS=${2:-5}; EPOCHS=${3:-2}; TOPK=${4:-5}; N=${5:-10}
TAG="${STRAT}_${N}c_${ROUNDS}r_${EPOCHS}e"
export FL_DATA_ROOT="/mnt/c/RESEARCH PAPER/FL_DATA/clients_merged_${N}"
mkdir -p logs
python server.py --strategy "$STRAT" --rounds "$ROUNDS" --clients "$N" --topk "$TOPK" --tag "$TAG" > "logs/${TAG}_server.log" 2>&1 &
sleep 10
for i in $(seq 1 "$N"); do
  python client.py --cid "$i" --epochs "$EPOCHS" > "logs/${TAG}_client$i.log" 2>&1 &
  sleep 2
done
wait
echo "Done: $TAG"
