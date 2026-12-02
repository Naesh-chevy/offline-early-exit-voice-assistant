# results_147_0: Raspberry Pi 4B draft numbers

`pi4_projected.csv` gives low / central / high latency for each part of the pipeline on a Raspberry Pi 4B
(4x Cortex-A72, 4 threads).

## How the numbers are computed

1. **Encoder compute.** Multiply-accumulates (MACs) of each encoder segment, counted from the architecture in
   `configs/train_encoder.yaml` at our 4 s input (200 positions). The same formula at 30 s gives 18.47 GMAC,
   which matches the 18.48 GMAC that the QUADS paper reports for a Whisper tiny sized student on FSC.
2. **Pi 4 throughput.** Published TFLite/XNNPACK results on the Pi 4 give the fp32 speed (GMAC/s) and the int8
   speedup over fp32. The low and high values and their sources are in `configs/projection_pi4.yaml`.
   The central value is the geometric mean of low and high.
3. **Latency** = MACs / throughput, with int8 segments divided by the int8 speedup.
4. **Early exit.** The mean cost per clip uses the exit counts from `bench_exits.py` on the 200 FSC test clips.
5. **Features and wake word** are scaled from the laptop measurements in `results/*_laptop_*`.

The `basis` column gives the method for each row, and `measured_pi4` holds the bench result from the Pi.

## Regenerate

```bash
python -m src.measure.project_pi4 --laptop_exits results/*_laptop_bench_exits_lam*/bench_exits_summary.csv --measured results
```

With `--measured results`, the Pi 4B bench runs in `results/` (`target=pi4`, from `src/measure/run_suite.sh`)
fill the `measured_pi4` and `measured_over_central` columns.
