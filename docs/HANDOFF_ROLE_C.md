# Handoff to Role C: placeholder audio, laptop data, projected Pi 4 data

From Jaideep (Role A), 2026-12-02. This gives you everything to build and test the wake word sweep, the own voice
evaluation and the pipeline tests now, before the real recordings and the Pi numbers exist. Three kinds of data,
kept apart on purpose. The `147_0` prefix or suffix always means placeholder or projected, never measured:

| Kind | Where | Can it go in the paper? |
|---|---|---|
| **Placeholder audio** (synthetic TTS) | `data/own/placeholder_147_0/` (git ignored, make it with the script below) | **No.** Only for building and testing code |
| **Real laptop measurements** | `results/*_laptop_*` (CSVs with git hash, `target=laptop`) | Only as "laptop", never as Pi numbers |
| **Projected Pi 4 numbers** | `results_147_0/pi4_projected.csv` (`status=PROJECTED_NOT_MEASURED`) | Only if called projected; replaced by real Pi numbers later |

The real Pi 4B numbers come from `bash src/measure/run_suite.sh pi4 configs/device.yaml` on the Pi.

## 1. Placeholder audio (prefix `147_0_`)

Every file name starts with `147_0_`. When the real recordings come in, they replace these files with the same names
and the same manifest columns, so your code does not change.

Make it (about 10 s, deterministic, same files on every machine):
```bash
pip install piper-tts
python -m piper.download_voices --download-dir data/raw/tts_voices en_US-libritts_r-medium   # 78 MB, offline TTS, 904 voices
python data/make_placeholder_audio.py                        # 10 min room noise
python data/make_placeholder_audio.py --noise_minutes 120    # full 2 h, like the planned Pi recording (~230 MB)
```

What is in `data/own/placeholder_147_0/` (16 kHz, mono, 16 bit):

| Folder | Count | What | For your task |
|---|---|---|---|
| `wake/` | 30 | "marvin", 1 s | C2.3 false reject rate |
| `wake_neg/` | 40 | marvel, martin, marlin, carving, marble, garden, morning, starving (5 each), 1 s | C2.1 / C2.4 hard negatives |
| `cmd/` | 130 | the 13 phrases from C3.2, 10 each, 4 s, FSC labels | C3 own voice evaluation |
| `session/` | 13 | "marvin ... <command>" in one 6 s file | C4.2 pipeline tests, A7 demo dry run |
| `noise/147_0_room_noise.wav` | 1 | fan, mains hum, clicks, distant talk, no "marvin" | C2.2, until the Pi recording replaces it |
| `manifest.csv` | | `path, action, object, location, text` (same as `fsc_test.csv`) + `kind, expected, tts_speaker, rt60_s, distance_db, snr_db, source` | |

Each clip gets a random TTS speaker, speed, distance (0 to -18 dB), room echo (RT60 0.15 to 0.6 s) and background
noise (SNR 5 to 30 dB). The `expected` column says what the system should do: `act`, `ignore_no_device` (washroom,
heat, music), `act_not_in_fsc` (living room) or `wake` / `no_wake`.

A smoke check ran the released models on these files, and the plumbing works end to end. The synthetic clips are
harder than FSC (many commands get rejected, and some sound-alike words fire the wake word). Use that as a hint of
what to look at, never as a result.

## 2. Real laptop data (Ryzen 7 260, 4 threads pinned, like the Pi)

- `results/*_laptop_bench_<model>_s{1,2,3}/bench.csv`: latency p50/p90, peak RSS for every model, 3 sessions
- `results/*_laptop_bench_exits_lam{10,5}/`: the real early exit path on the 200 FSC clips, one row per clip and
  system (early exit + reject, full encoder + reject, naive fp32), plus a summary
- Rerun all of it: `bash src/measure/run_suite.sh laptop configs/device_laptop.yaml`

Things to know: on x86 the int8 segments are slower than fp32 (normal for x86 without fast int8 paths). The exit
after layer 2 never fired on these 200 clips. The `fsc_test_200/manifest.csv` in the v0.1 release is cp1252, not
utf-8 (it was made on Windows); `bench_exits.py` reads both.

## 3. Projected Pi 4 numbers

`python -m src.measure.project_pi4 --laptop_exits results/*_laptop_bench_exits_lam*/bench_exits_summary.csv --measured results`

MACs of each segment (checked: the same formula at 30 s gives the QUADS paper's 18.48 GMAC) divided by published
Pi 4 throughput anchors in `configs/projection_pi4.yaml`, each with its source. Low / central / high per row.
With `--measured results` it puts the real Pi 4 numbers next to each projection once they exist (rows with
`target=pi4`), and `not measured` until then.

## Laptop test tip

If your laptop has an NVIDIA GPU without the CUDA libraries, TensorFlow crashes or hangs in the export tests.
Run `CUDA_VISIBLE_DEVICES=-1 python -m pytest -m "not device and not gpu"` (on Windows: `set CUDA_VISIBLE_DEVICES=-1` first).

## What I need back from you

- A note if `record_own.py` or the sweep need a different folder layout or columns than the manifest above.
- Nothing else is blocked on you from my side. The real room noise from the Pi mic comes to you as
  `147_0_room_noise.wav` with the same format.
