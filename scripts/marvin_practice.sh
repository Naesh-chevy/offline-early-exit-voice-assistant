#!/usr/bin/env bash
# Wake word practice on the pi: say "marvin", hear a beep in the earphone when it is accepted.
# Extra flags pass through, e.g.  scripts/marvin_practice.sh --wake_thresh 0.8
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/python -u -m src.runtime.marvin_practice "$@"
