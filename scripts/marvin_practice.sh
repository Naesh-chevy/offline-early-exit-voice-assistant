#!/usr/bin/env bash
# Wake word practice on the pi: say "marvin", hear a beep in the earphone and see the green LED light for 1 s when
# it is accepted. Its pin is status_led_pins.wake in configs/device.yaml (led_pin if that is null). Add --no_beep or drop the LED by running src.runtime.marvin_practice directly.
# Extra flags pass through, e.g.  scripts/marvin_practice.sh --wake_thresh 0.8
set -e
cd "$(dirname "$0")/.."
if pgrep -f "python.* -m src.actuators.gpio" > /dev/null; then
  echo "the LED listener is running and holds the green LED pin; stop it first (pkill -f 'src.actuators.gpio')"; exit 1
fi
exec .venv/bin/python -u -m src.runtime.marvin_practice --led "$@"
