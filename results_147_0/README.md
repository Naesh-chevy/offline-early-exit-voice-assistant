# results_147_0: projected Raspberry Pi 4B numbers

The `147_0` suffix marks projected or placeholder data (the placeholder audio uses the same `147_0_` prefix).
Nothing in this folder was measured on a Pi.

- `pi4_projected.csv`: low / central / high Pi 4B estimates from encoder MACs and published Pi 4 benchmarks
  (sources in `configs/projection_pi4.yaml`). Every row has `status=DRAFT`: estimated from encoder MACs and published Pi 4 benchmarks, not measured on a Pi.
- Regenerate, and add the real Pi numbers next to each row once they exist:
  `python -m src.measure.project_pi4 --laptop_exits results/*_laptop_bench_exits_lam*/bench_exits_summary.csv --measured results`
- Real measurements live in `results/` (one folder per run, with the git hash and `target=pi4` or `laptop`).
  When quoting a number from here in the paper or slides, call it projected.
