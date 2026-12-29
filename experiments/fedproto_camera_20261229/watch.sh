#!/bin/bash
kind="$1"
dir=experiments/fedproto_camera_20261229
while [ ! -f "$dir/$kind.exit" ]; do
 if [ -f "$dir/$kind.log" ]; then
  now=$(date +%s); modified=$(stat -c %Y "$dir/$kind.log"); age=$((now-modified))
  printf '%s RUNNING log_age_seconds=%s\n' "$(date -Is)" "$age" >> "$dir/$kind.monitor.log"
  if [ "$age" -gt 5400 ]; then printf '%s STALLED\n' "$(date -Is)" >> "$dir/$kind.monitor.log"; fi
 fi
 sleep 300
done
printf '%s FINISHED exit=%s\n' "$(date -Is)" "$(cat "$dir/$kind.exit")" >> "$dir/$kind.monitor.log"
