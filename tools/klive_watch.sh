#!/bin/bash
# Usage: klive_watch.sh SLUG REGEX   prints NEW live-log lines matching REGEX every ~90 s; exits when the kernel is done
export KAGGLE_API_TOKEN=dummy
slug=$1; re=$2; seen=/tmp/klive_seen_$slug.txt; : > $seen
while true; do
  timeout 40 kaggle kernels logs adityachauhanx/$slug --follow 2>/dev/null | grep -E "$re" | while IFS= read -r line; do
    if ! grep -qxF "$line" $seen; then echo "$line" >> $seen; echo "$line" | cut -c1-260; fi
  done
  s=$(kaggle kernels status adityachauhanx/$slug 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g')
  case "$s" in COMPLETE*|ERROR*|CANCEL*) echo "KERNEL $slug $s"; exit 0;; esac
  sleep 50
done
