#!/usr/bin/env bash
# All device measurements in one go (TEAM_TASKS A6 + A5.3), with run names that summarize_pi4.py understands.
#
#   laptop:  bash src/measure/run_suite.sh laptop configs/device_laptop.yaml
#   pi 4:    bash src/measure/run_suite.sh pi4 configs/device.yaml        (inside tmux, after docs/PI_SETUP.md section 8)
#
# Makes results/<stamp>_<tag>_bench_<model>_s<1..3>/bench.csv and results/<stamp>_<tag>_bench_exits_lam{10,5}/.
# On the pi: let it cool between sessions (COOL_S seconds, default 60), and check temp_c / governor in the csvs.
set -euo pipefail
TAG=${1:?tag, e.g. laptop or pi4}
CFG=${2:?device config}
COOL_S=${COOL_S:-60}
PY=${PY:-python}

MODELS=(
  naive_fp32:export/naive_fp32.tflite
  wakeword_int8:export/wakeword_int8.tflite
  quads_8bit_fp32:export/quads_8bit_fp32.tflite
  lam10_seg1_int8:export/lam10/seg1_int8.tflite
  lam10_seg2_int8:export/lam10/seg2_int8.tflite
  lam10_seg3_int8:export/lam10/seg3_int8.tflite
  lam5_seg1_int8:export/lam5/seg1_int8.tflite
  lam5_seg2_int8:export/lam5/seg2_int8.tflite
  lam5_seg3_int8:export/lam5/seg3_int8.tflite
)

for s in 1 2 3; do
  for m in "${MODELS[@]}"; do
    name=${m%%:*}; path=${m#*:}
    if [[ ! -f $path ]]; then echo "skip $name, $path missing"; continue; fi
    $PY -m src.measure.bench --model "$path" --run_name "${TAG}_bench_${name}_s${s}" --device_cfg "$CFG" | tail -1
  done
  [[ $s -lt 3 ]] && { echo "cooling ${COOL_S}s"; sleep "$COOL_S"; }
done

for lam in 10 5; do
  $PY -m src.measure.bench_exits --seg_dir "export/lam${lam}" --run_name "${TAG}_bench_exits_lam${lam}" --device_cfg "$CFG" | tail -1
done
