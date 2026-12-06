#!/usr/bin/env bash
# Full live demo on the pi: "marvin" (beep, green LED blinks) + command -> room LED, or the red LED blinks on a reject. Starts the LED listener in the background if none is
# running (its log: results/led_listener.log) and stops it again at the end.
# Every command prints the exit that decided it and the LED state the listener reports.
# Extra flags pass through, e.g.  scripts/live_demo.sh --wake_thresh 0.8 --cooldown 1.5
# WIRING: pins come from configs/device.yaml -> actuators.gpio (or DEVICE_CFG=...); printed at start.
# A listener that is already running keeps the pins it read when it started: restart it after a rewire.
set -e
cd "$(dirname "$0")/.."
CFG=${DEVICE_CFG:-configs/device.yaml}
mkdir -p results
.venv/bin/python -m src.actuators.gpio --device_cfg "$CFG" --pins
if ! pgrep -f "python.* -m src.actuators.gpio" > /dev/null; then
  .venv/bin/python -u -m src.actuators.gpio --device_cfg "$CFG" > results/led_listener.log 2>&1 &
  LISTENER=$!
  trap 'kill $LISTENER 2>/dev/null || true' EXIT
  for _ in $(seq 1 20); do grep -q "^listening" results/led_listener.log 2>/dev/null && break; sleep 0.5; done
  sleep 1   # the listener sets up the pins right after printing
  kill -0 $LISTENER 2>/dev/null || { echo "LED listener did not start:"; cat results/led_listener.log; exit 1; }
  echo "started the LED listener ($(head -1 results/led_listener.log))"
else
  echo "using the LED listener that is already running"
fi
echo
echo "say 'marvin', wait for the beep, then one of these (the model knows kitchen, bedroom, washroom, or no room):"
echo "   kitchen     -> 'turn on the kitchen lights' / 'turn off the kitchen lights'"
echo "   living room -> 'turn on the lights' / 'turn off the lights'   NO room word; 'living room' is not a word it knows"
echo "   bedroom     -> 'turn on the bedroom lights' / 'turn off the bedroom lights'"
echo "   green LED blinks on 'marvin'; red LED blinks when a command is rejected"
echo
.venv/bin/python -u -m src.runtime.pipeline --device_cfg "$CFG" --seg_dir export/lam10 --beep "$@"
