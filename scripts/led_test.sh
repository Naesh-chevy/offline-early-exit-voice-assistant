#!/usr/bin/env bash
# LED test on the pi: three room LEDs (on/off state of each light) and two status LEDs (green blinks on the wake
# word, red blinks when a command is rejected).
# WIRING: every pin comes from configs/device.yaml -> actuators.gpio (room_led_pins, status_led_pins, led_pin).
#   To rewire, edit only that file; this script, the listener and the live demo print the pins from it.
#   Print them any time with:  .venv/bin/python -m src.actuators.gpio --pins
#   Another config:  DEVICE_CFG=configs/my_board.yaml scripts/led_test.sh
# 1. starts the LED listener in the background (its log: results/led_listener.log)
# 2. wiring check: each room LED on then off, then the green and the red LED blink
# 3. runs the live demo: "marvin" (green blinks, beep), then a command. For every command the terminal shows the exit
#    that decided it (and which layers were skipped) and the LED state the listener reports, e.g.
#      ACT at exit 2 (after layer 3, layer 4 skipped): kitchen_lights on, sent (encoder 84 ms, 1.9 s heard)
#      LED confirmed by listener:  kitchen=ON (GPIO 17, pin 11)  bedroom=off (...)  livingroom=off (...)
#    A rejected command ("please repeat", not a device we have) blinks red and changes no room LED.
# usage: scripts/led_test.sh            wiring check, then the live demo (Ctrl+C stops both)
#        scripts/led_test.sh --check    wiring check only
#        scripts/led_test.sh --wake_thresh 0.8 ...   extra flags go to the live demo
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CFG=${DEVICE_CFG:-configs/device.yaml}
mkdir -p results
$PY -m src.actuators.gpio --device_cfg "$CFG" --pins

pkill -f "python.* -m src.actuators.gpio" 2>/dev/null || true      # an old listener would hold the pins
sleep 0.5
$PY -u -m src.actuators.gpio --device_cfg "$CFG" > results/led_listener.log 2>&1 &
LISTENER=$!
trap 'kill $LISTENER 2>/dev/null || true' EXIT
for _ in $(seq 1 20); do grep -q "^listening" results/led_listener.log 2>/dev/null && break; sleep 0.5; done
sleep 1   # the listener sets up the pins right after printing
if ! kill -0 $LISTENER 2>/dev/null; then echo "LED listener did not start:"; cat results/led_listener.log; exit 1; fi
echo "LED listener running ($(head -1 results/led_listener.log))"

send() { mosquitto_pub -t "home/$1/set" -m "{\"action\": \"$2\", \"value\": null}"; }
indicate() { mosquitto_pub -t home/indicator -m "{\"event\": \"$1\", \"why\": \"wiring check\"}"; }
status() { mosquitto_sub -t home/status -C 1 -W 2 2>/dev/null || echo "(no status)"; }
echo
echo "wiring check, watch the LEDs:"
for room in kitchen bedroom livingroom; do
  send ${room}_lights on;  sleep 0.3; echo "  $room ON    listener: $(status)"; sleep 1.2
  send ${room}_lights off; sleep 0.3; echo "  $room off   listener: $(status)"; sleep 0.5
done
indicate wake;   echo "  green should blink 3x (wake)"; sleep 1.5
indicate reject; echo "  red should blink 3x (reject)"; sleep 1.5
echo "  listener log:"; tail -n 8 results/led_listener.log | sed 's/^/    /'
if [ "$1" = "--check" ]; then exit 0; fi

echo
echo "say 'marvin' (green blinks, beep), then one of these (the model knows kitchen, bedroom, washroom, or no room):"
echo "   kitchen     -> 'turn on the kitchen lights' / 'turn off the kitchen lights'"
echo "   living room -> 'turn on the lights' / 'turn off the lights'   NO room word; 'living room' is not a word it knows"
echo "   bedroom     -> 'turn on the bedroom lights' / 'turn off the bedroom lights'"
echo "   anything unsure or out of scope blinks red"
echo
echo "Ctrl+C to stop."
$PY -u -m src.runtime.pipeline --device_cfg "$CFG" --seg_dir export/lam10 --beep "$@"
