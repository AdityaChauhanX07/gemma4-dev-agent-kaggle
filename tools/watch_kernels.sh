#!/bin/bash
# Usage: watch_kernels.sh slug1 slug2 ...   exits (printing statuses) when any listed kernel is COMPLETE/ERROR/CANCELED
export KAGGLE_API_TOKEN=dummy
while true; do
  done_any=0; line=""
  for k in "$@"; do
    s=$(kaggle kernels status adityachauhanx/$k 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g')
    line="$line $k=$s"
    case "$s" in COMPLETE*|ERROR*|CANCEL*) done_any=1;; esac
  done
  if [ $done_any = 1 ]; then echo "$(date -u +%H:%M:%S)$line"; exit 0; fi
  sleep 60
done
