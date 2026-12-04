#!/usr/bin/env bash
# Two LED test on the pi: kitchen LED on GPIO 17 (pin 11), living room LED on GPIO 18 (pin 12), ground on pin 6.
# 1. starts the LED listener in the background (its log: results/led_listener.log)
# 2. blinks each LED once so the wiring can be checked
# 3. runs the live demo: "marvin" (beep), then a command. For every command the terminal shows the exit that decided
#    it (and which layers were skipped) and the LED state the listener reports, e.g.
#      ACT at exit 2 (after layer 3, layer 4 skipped): kitchen_lights on, sent (encoder 84 ms, 1.9 s heard)
#      LED confirmed by listener:  kitchen=ON (GPIO 17, pin 11)  bedroom=off (GPIO 27, pin 13)  livingroom=off (GPIO 18, pin 12)
# Bedroom (GPIO 27, pin 13) has no LED in this test; its state still shows in the terminal.
# usage: scripts/2LED_test.sh            wiring check, then the live demo (Ctrl+C stops both)
#        scripts/2LED_test.sh --check    wiring check only
#        scripts/2LED_test.sh --wake_thresh 0.8 ...   extra flags go to the live demo
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results

pkill -f "python.* -m src.actuators.gpio" 2>/dev/null || true      # an old listener would hold the pins
sleep 0.5
$PY -u -m src.actuators.gpio > results/led_listener.log 2>&1 &
LISTENER=$!
trap 'kill $LISTENER 2>/dev/null || true' EXIT
for _ in $(seq 1 20); do grep -q "^listening" results/led_listener.log 2>/dev/null && break; sleep 0.5; done
sleep 1   # the listener sets up the pins right after printing
if ! kill -0 $LISTENER 2>/dev/null; then echo "LED listener did not start:"; cat results/led_listener.log; exit 1; fi
echo "LED listener running ($(head -1 results/led_listener.log))"

send() { mosquitto_pub -t "home/$1/set" -m "{\"action\": \"$2\", \"value\": null}"; }
status() { mosquitto_sub -t home/status -C 1 -W 2 2>/dev/null || echo "(no status)"; }
echo
echo "wiring check, watch the LEDs:"
for room in kitchen livingroom; do
  case $room in kitchen) where="GPIO 17, pin 11";; livingroom) where="GPIO 18, pin 12";; esac
  send ${room}_lights on;  sleep 0.3; echo "  $room ON   ($where)   listener: $(status)"; sleep 1.2
  send ${room}_lights off; sleep 0.3; echo "  $room off  ($where)   listener: $(status)"; sleep 0.5
done
if [ "$1" = "--check" ]; then exit 0; fi

echo
echo "say 'marvin', wait for the beep, then one of these (the model knows kitchen, bedroom, washroom, or no room):"
echo "   kitchen     -> 'turn on the kitchen lights' / 'turn off the kitchen lights'   (GPIO 17, pin 11)"
echo "   living room -> 'turn on the lights' / 'turn off the lights'   NO room word; 'living room' is not a word it knows (GPIO 18, pin 12)"
echo "   bedroom     -> 'turn on the bedroom lights' / 'turn off the bedroom lights'   (GPIO 27, pin 13)"
echo
echo "Ctrl+C to stop."
$PY -u -m src.runtime.pipeline --seg_dir export/lam10 --beep "$@"
