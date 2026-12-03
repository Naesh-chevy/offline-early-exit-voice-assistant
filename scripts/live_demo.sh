#!/usr/bin/env bash
# Full live demo on the pi: "marvin" (beep) + command -> LED. Start the LED listener first in another terminal:
#   .venv/bin/python -m src.actuators.gpio
# Extra flags pass through, e.g.  scripts/live_demo.sh --wake_thresh 0.8 --cooldown 1.5
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/python -u -m src.runtime.pipeline --seg_dir export/lam10 --beep "$@"
