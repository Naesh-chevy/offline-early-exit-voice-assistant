# Problems found on the Raspberry Pi 4B (bring-up, 2026-12-02)

Pi 4B 4 GB, Raspberry Pi OS Lite 64-bit (Debian 13 Trixie, kernel 6.18), Python 3.13.5, ai-edge-litert 2.4.1.

| # | Problem | Cause | Fix / status |
|---|---|---|---|
| 1 | `pytest -m device` stops with 10 collection errors (`No module named 'torch'`) | `test_baseline, test_distill, test_eval_exits, test_exits, test_export, test_loss, test_measure, test_quads, test_resume, test_wakeword` import torch at module level; torch is deliberately not installed on the Pi | Run the torch-free files explicitly: `pytest tests/test_actuators.py tests/test_configs.py tests/test_data.py tests/test_mic.py tests/test_pipeline.py tests/test_summary_pi4.py tests/test_runtime_no_torch.py` → all pass except the dataset tests, which skip. **Open:** use `pytest.importorskip("torch")` so `-m device` works; the device tests in `test_export.py` and `test_measure.py` can't run on the Pi until then |
| 2 | `test_mic_records_one_second`: `PortAudioError: Invalid sample rate` | The USB mic (AB13X USB Audio) only supports 48 kHz stereo and PortAudio does not resample | ALSA `plug` default device in `~/.asoundrc` (see `docs/PI_SETUP.md` §7). No code change. All 5 mic tests pass |
| 3 | `data/own/fsc_test_200/manifest.csv` is not utf-8 | File was written on Windows (cp1252) | `bench_exits.py` already reads both. `data/make_subset.py` should write utf-8 |
| 4 | `pi_models.zip` warns "appears to use backslashes as path separators" | Zip made on Windows | Harmless, unzip puts the files in the right folders |
| 5 | Live demo rejects nearly every command | Encoder confidence collapses on the USB earphone mic (domain shift from FSC); the same Pi pipeline is confident and correct on recorded FSC clips | **Open:** better mic; see `docs/PROGRESS_REPORT.md` |
| 6 | Live loop triggers about 120 times in a few minutes | Room hiss (RMS ≈ 0.008) is at `vad_energy_thresh` 0.01, so every capture runs the full 4 s; a false wake trigger mid-command restarts the loop at once | **Fixed in code, check on the Pi:** `run_live` waits `--cooldown` (1 s) and clears the ring buffer after each command; the pipeline measures room noise for 1.5 s at start and sets the speech threshold to 3x the median noise (between the config value and 0.04) |
| 7 | `src.actuators.gpio` has no `__main__` | Not written yet (A5.1) | **Fixed in code, check on the Pi:** `python -m src.actuators.gpio` starts the listener and logs each command |

No torch import error in the runtime: `pipeline`, `bench`, `bench_exits` and `summarize_pi4` all run without torch.
