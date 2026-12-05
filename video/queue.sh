#!/usr/bin/env bash
# queue.sh case1 case2 ... : run cases sequentially, log each
cd "$(dirname "$0")"
for c in "$@"; do
  echo "start $c $(date -u +%H:%M:%S)" >> /opt/gmb/logs/queue.log
  ./runcase.sh $c > /opt/gmb/logs/run-$c.log 2>&1
  echo "end $c rc=$? $(date -u +%H:%M:%S)" >> /opt/gmb/logs/queue.log
done
echo QDONE >> /opt/gmb/logs/queue.log