#!/bin/bash
# usage: ./run_trial.sh <fedavg|scoring> <rounds> <local_epochs> [topk]
# example: ./run_trial.sh fedavg 5 2
#          ./run_trial.sh scoring 5 2 2
STRAT=${1:-fedavg}
ROUNDS=${2:-5}
EPOCHS=${3:-2}
TOPK=${4:-2}
TAG="${STRAT}_${ROUNDS}r_${EPOCHS}e"

export FL_DATA_ROOT="/mnt/g/TEST FL PAC/clients_merged"
mkdir -p logs

python server.py --strategy "$STRAT" --rounds "$ROUNDS" --clients 4 --topk "$TOPK" --tag "$TAG" \
  > "logs/${TAG}_server.log" 2>&1 &
sleep 10

for i in 1 2 3 4; do
  python client.py --cid $i --epochs "$EPOCHS" > "logs/${TAG}_client$i.log" 2>&1 &
done

wait
echo "Done: $TAG"
grep -h "fit:" logs/${TAG}_client*.log | tail -n 8
tail -n 3 "logs/${TAG}_server.log"
