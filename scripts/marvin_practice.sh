#!/usr/bin/env bash
# Wake word practice on the pi: say "marvin", hear a beep in the earphone and see the LED on GPIO 18 (pin 12)
# light for 1 s when it is accepted. Add --no_beep or drop the LED by running src.runtime.marvin_practice directly.
# Extra flags pass through, e.g.  scripts/marvin_practice.sh --wake_thresh 0.8
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/python -u -m src.runtime.marvin_practice --led "$@"
