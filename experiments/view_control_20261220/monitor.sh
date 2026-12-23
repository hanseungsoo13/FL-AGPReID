#!/usr/bin/env bash
set -u
base=experiments/view_control_20261220
while :; do
  all_finished=1
  for job in mixed_cargo central_cargo central_cp2108 central_vdt_cargo; do
    status=$(cat "$base/$job.status" 2>/dev/null || printf 'missing')
    case "$job" in
      mixed_cargo) session=vc_mixed_20261220 ;;
      central_cargo) session=vc_cargo_vit_20261220 ;;
      central_cp2108) session=vc_cp_vit_20261220 ;;
      central_vdt_cargo) session=vc_cargo_vdt_20261220 ;;
    esac
    if [ "$status" = training ] || [ "$status" = evaluating ]; then
      all_finished=0
      if ! tmux has-session -t "$session" 2>/dev/null; then
        printf 'unexpected_exit\n' > "$base/$job.status"
        status=unexpected_exit
      fi
    fi
    age=0
    if [ -f "$base/$job.log" ]; then age=$(( $(date +%s) - $(stat -c %Y "$base/$job.log") )); fi
    printf '%s %s status=%s log_age_seconds=%s\n' "$(date -u +%FT%TZ)" "$job" "$status" "$age" >> "$base/monitor.log"
    if [ "$age" -gt 7200 ] && { [ "$status" = training ] || [ "$status" = evaluating ]; }; then
      printf '%s %s progress_stale\n' "$(date -u +%FT%TZ)" "$job" >> "$base/alerts.log"
    fi
  done
  [ "$all_finished" = 1 ] && exit 0
  sleep 300
done
