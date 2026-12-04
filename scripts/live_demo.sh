#!/usr/bin/env bash
# Full live demo on the pi: "marvin" (beep) + command -> LED. Starts the LED listener in the background if none is
# running (its log: results/led_listener.log) and stops it again at the end.
# Every command prints the exit that decided it and the LED state the listener reports.
# Extra flags pass through, e.g.  scripts/live_demo.sh --wake_thresh 0.8 --cooldown 1.5
set -e
cd "$(dirname "$0")/.."
mkdir -p results
if ! pgrep -f "python.* -m src.actuators.gpio" > /dev/null; then
  .venv/bin/python -u -m src.actuators.gpio > results/led_listener.log 2>&1 &
  LISTENER=$!
  trap 'kill $LISTENER 2>/dev/null || true' EXIT
  for _ in $(seq 1 20); do grep -q "^listening" results/led_listener.log 2>/dev/null && break; sleep 0.5; done
  sleep 1   # the listener sets up the pins right after printing
  kill -0 $LISTENER 2>/dev/null || { echo "LED listener did not start:"; cat results/led_listener.log; exit 1; }
  echo "started the LED listener ($(head -1 results/led_listener.log))"
else
  echo "using the LED listener that is already running"
fi
.venv/bin/python -u -m src.runtime.pipeline --seg_dir export/lam10 --beep "$@"
