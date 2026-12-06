# Offline early exit voice assistant

[![tests](https://github.com/Naesh-chevy/offline-early-exit-voice-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Naesh-chevy/offline-early-exit-voice-assistant/actions/workflows/tests.yml)

A voice assistant for smart home lights that runs fully offline. It listens on a live microphone,
understands commands like "turn on the kitchen lights", and switches a light on a Raspberry Pi.
No audio, transcript or command leaves the device. There is no cloud path and no LLM in the pipeline.

This is a course project for ECE 690OD (On Device Deep Learning) at UMass Amherst.

## Scope

- Commands: lights on and off in the kitchen, bedroom and living room.
- FSC has no "living room", so a command with no room (for example "turn on the lights") means the living room.

| Spoken (examples) | Model output (action / object / location) | Command |
|---|---|---|
| "turn on / off the kitchen lights" | activate or deactivate / lights / kitchen | `kitchen_lights on / off` |
| "turn on / off the bedroom lights" | activate or deactivate / lights / bedroom | `bedroom_lights on / off` |
| "turn on / off the lights", "lights on / off" | activate or deactivate / lights / none | `livingroom_lights on / off` |

Anything else the model recognises (washroom lights, lamp, music, heat, volume, ...) is refused by the registry.
The commands are defined in `src/actuators/registry.py` (`DEVICES`, `ACTION_MAP`, `DEFAULT_ROOM`). A new device
built from the model's existing labels (for example `washroom_lights`) is a registry edit plus a pin in
`room_led_pins` (`configs/device.yaml`). A word outside the labels ("garage", "living room") needs retraining.
- Target device: Raspberry Pi 4B (64 bit Raspberry Pi OS). The setting is in `configs/device.yaml`.
- The first plan also had curtains and a thermostat. We dropped them, and some old notes in `docs/` still mention them.

## How it works

1. **Wake word.** A small depthwise separable CNN listens for "marvin". It is trained with quantization aware
   training and exported as an int8 TFLite model (33 KB).
2. **Encoder.** A Whisper tiny encoder (4 layers) reads about 4 seconds of audio instead of 30. It was distilled
   from a Whisper base teacher that we fine tuned on Fluent Speech Commands. There is no decoder.
3. **Early exits.** There are exits after encoder layers 2, 3 and 4. Each exit has an intent head (action, object,
   location) and a decision head with three outcomes: ACT (confident, stop), CONTINUE (run the next layer) and
   REJECT (ask the user to repeat).
4. **Segmented runtime.** The encoder is exported as three separate int8 TFLite segments. When an exit says ACT or
   REJECT, the later segments never run.
5. **Validation.** The predicted command is checked against a device registry before anything is sent.
6. **Actuators.** The command goes out over MQTT. A listener on the Pi keeps an on/off state per room light, drives
   the LEDs on GPIO (one pin per room, or one shared LED) and reports the room states back on `home/status`.
7. **Status LEDs.** A green LED blinks when the wake word is heard and a red LED blinks when a command is rejected
   (exit policy unsure, not a device we have, or refused by the registry). The pipeline sends these events on
   `home/indicator` and the listener blinks the LEDs. Pins: `status_led_pins` in `configs/device.yaml`.

There is no transcript at any point: the encoder output goes straight to the intent heads.

The parts we wrote ourselves (no early exit library): the exit heads, the ACT / CONTINUE / REJECT decision logic,
the asymmetric action loss, the threshold policy and the segmented TFLite runtime.

The asymmetric loss charges a wrong device action lambda times more than a reject. We tried lambda = 1, 2, 5 and 10.

## Results so far

Test set of Fluent Speech Commands, 3793 clips. Thresholds were picked on the validation split. One training seed.

| System | Wrong action | Reject | Mean exit (1 = layer 2, 3 = layer 4) |
|---|---|---|---|
| Naive baseline (fp32 Whisper tiny, no exits) | 1.24% | none | n/a |
| Full encoder + reject, lambda 10 | 0.90% | 0.74% | 3.00 |
| Early exit + reject, lambda 10 | 0.92% | 0.66% | 2.74 |
| Early exit + reject, lambda 5 | 1.27% | 1.13% | 2.58 |
| Early exit, lambda 2 | 2.14% | 0.08% | 1.07 |
| Early exit, lambda 1 | 2.53% | 0.03% | 1.00 |

Other numbers:

- int8 costs 0 to 0.1 points of accuracy. The encoder segments are 8.3 MB in int8 and 31.4 MB in fp32.
- Wake word (int8): 99.35% accuracy, 7.2% false rejects, about 90 false accepts per hour. That last number comes
  from only about 80 seconds of held out noise, so treat it as a rough upper bound.
- Early exit saves about 6 to 10% of the encoder layers. That is a small saving, and it costs no accuracy at lambda 10.
- The difference between early exit and the naive baseline is about 12 clips out of 3793 on one seed. We do not
  claim it is statistically significant yet.

## Measured on the Raspberry Pi 4B

Raspberry Pi 4B (4 GB), Pi OS Lite 64-bit, Python 3.13, ai-edge-litert 2.4.1 with XNNPACK and 4 threads, performance
governor. Measured with `bash src/measure/run_suite.sh pi4 configs/device.yaml`; no sample was throttled. Tables come from
`results/pi4_summary.csv` and `results/pi4_exits_summary.csv` (`python -m src.measure.summarize_pi4`).

Early exit on the 200-clip FSC test subset, timed on the Pi:

| System | λ | wrong action | reject | exits 1/2/3 | encoder mean ms | features p50 ms | laptop encoder ms |
|---|---|---|---|---|---|---|---|
| early_exit_reject | 10 | 0.0% | 1.5% | 0/60/140 | 147.6 | 11.4 | 19.4 |
| full_encoder_reject | 10 | 0.0% | 2.0% | 0/0/200 | 157.6 | 11.4 | 20.8 |
| naive_fp32 | – | 0.5% | 0.0% | 0/0/200 | 191.9 | 11.4 | 13.6 |
| early_exit_reject | 5 | 1.0% | 0.5% | 0/99/101 | 150.1 | 15.2 | 19.7 |
| full_encoder_reject | 5 | 1.0% | 1.0% | 0/0/200 | 172.4 | 15.2 | 22.6 |
| naive_fp32 | – | 0.5% | 0.0% | 0/0/200 | 193.4 | 15.2 | 13.6 |

Per model (bench.py, median over 3 sessions):

| Model | p50 ms | range of 3 sessions | p99 ms | peak RSS MB | GMAC/s | laptop p50 ms | Pi / laptop |
|---|---|---|---|---|---|---|---|
| naive_fp32 | 188.7 | 186.1–192.5 | 209.2 | 112.6 | 8.82 | 13.36 | 14.1× |
| quads_8bit_fp32 | 192.9 | 188.9–194.1 | 204.9 | 112.6 | 8.62 | 13.36 | 14.4× |
| wakeword_int8 | 3.4 | 3.4–3.4 | 3.5 | 51.7 | – | 0.24 | 14.6× |
| lam10_seg1_int8 | 78.3 | 78.1–78.6 | 86.8 | 61.6 | 11.42 | 10.13 | 7.7× |
| lam10_seg2_int8 | 45.3 | 45.2–45.6 | 46.7 | 56.7 | 8.49 | 5.88 | 7.7× |
| lam10_seg3_int8 | 33.4 | 33.4–33.5 | 34.2 | 56.7 | 11.51 | 4.23 | 7.9× |
| lam5_seg1_int8 | 81.2 | 81.0–81.3 | 82.5 | 61.4 | 11.02 | 10.55 | 7.7× |
| lam5_seg2_int8 | 45.5 | 45.3–45.7 | 50.3 | 56.7 | 8.46 | 5.87 | 7.7× |
| lam5_seg3_int8 | 45.1 | 45.0–45.1 | 45.4 | 56.6 | 8.53 | 5.84 | 7.7× |

- The int8 λ=10 encoder (157.6 ms per command) is 1.2× faster than the fp32 encoder (191.9 ms). The Cortex-A72 has no
  int8 dot-product instruction, so the gain is modest. On the x86 laptop int8 was slower than fp32.
- Early exit saves 6.3% of encoder time at λ=10 (147.6 vs 157.6 ms), with the same wrong-action and reject rates as
  the laptop. One command costs about 159 ms of compute after the user stops speaking.
- Peak RSS is at most 113 MB. Energy is not measured yet (no INA226).
- Full write-up, including the live microphone test: `docs/PROGRESS_REPORT.md`.

Not done yet: energy on the Pi, a second benchmark (SLURP), multiple seeds, and the
QUADS style prior method comparison (the code is written in `src/baselines/quads.py` but not trained).

## Repo layout

```
configs/            yaml configs (device, training, export, eval)
data/               scripts to download and prepare the datasets (data itself is not in git)
src/audio/          mic capture, VAD, log mel features
src/wakeword/       DS CNN model, quantization aware training, export
src/encoder/        Whisper tiny student, distillation, exit heads, asymmetric loss, policy, evaluation
src/export/         segmented TFLite export helpers
src/runtime/        on device pipeline and the segmented runtime
src/actuators/      device registry, MQTT client, GPIO, mock actuators
src/measure/        latency, memory and energy tools
src/baselines/      naive fp32 baseline and the QUADS style prior method
scripts/            live demo, LED test and wake word practice launchers for the Pi
report/             end-to-end LaTeX report: main.tex / main.pdf, design decisions, maths, open worklist
                    (build: cd report && pdflatex main.tex && pdflatex main.tex; pin table: python report/gen_pins.py)
tests/              pytest suite
results/            CSV logs, one folder per run
docs/               notes, AI use disclosure, milestone reports;
                    docs/guides/: wiring_guide.pdf (5-LED board) and recording_guide.pdf (own voice data)
gpu_package/        Colab notebook and instructions for training on a GPU
```

## Setup and tests

Python 3.11 is the target. Clone, make a virtual environment, install the laptop requirements and run the tests
that need no GPU or Pi:

```bash
git clone https://github.com/Naesh-chevy/offline-early-exit-voice-assistant.git
cd offline-early-exit-voice-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, the CPU build is much smaller
pip install -r requirements.txt
python -m pytest -m "not device and not gpu"
```

Things that tripped us up on a fresh clone:

- On Linux `sounddevice` needs PortAudio: `sudo apt install libportaudio2`. Without it the mic code fails to import.
- On a machine with an NVIDIA GPU but no CUDA libraries, TensorFlow can crash or hang in the export tests. Run
  `CUDA_VISIBLE_DEVICES=-1 python -m pytest -m "not device and not gpu"` (Windows: `set CUDA_VISIBLE_DEVICES=-1` first).
- The trained models and the label map are not in git. Get them from the
  [v0.1-models release](https://github.com/Naesh-chevy/offline-early-exit-voice-assistant/releases/tag/v0.1-models):
  unzip `pi_models.zip` into `export/` and put `fsc_labels.json` in `data/prepared/`. The torch checkpoints
  (`training_checkpoints.zip`) go in `checkpoints/`, only needed for `eval_exits.py` without `--int8_only`.
- GitHub Actions runs the same test command on every pull request (`.github/workflows/tests.yml`).

Tests marked `device` need the real Raspberry Pi, and tests marked `gpu` need a GPU.

## Live demo on the Pi

```bash
.venv/bin/python -m src.actuators.gpio   # terminal 1: LED listener (mosquitto must be running)
scripts/marvin_practice.sh               # wake word only: beep on the earphone when "marvin" is accepted
scripts/live_demo.sh                     # "marvin" (beep), then the command; prints the LED state the listener reports
scripts/led_test.sh --check              # wiring check of all five LEDs (3 rooms, green wake, red reject)
```

LED pins come only from `configs/device.yaml` → `actuators.gpio`; print them with
`.venv/bin/python -m src.actuators.gpio --pins`. Now: kitchen GPIO 17, bedroom 27, living room 18, green (wake) 22,
red (reject) 23.

Every run writes `results/<YYYYmmdd_HHMMSS>_live_session/` (or `_marvin_practice/`): `timeline.txt` with every wake
check and its p(marvin), the command, the LED state, the cooldown and buffer clears; `wake_log.csv`; `events.csv`; and
the session audio. `--replay file.wav` reruns a recording through the same loop. Setup: `docs/PI_SETUP.md`; status
and open tuning items: `docs/PROGRESS_REPORT.md`.

## Training

Datasets and trained models are not stored in this repo. Training was done on a Colab GPU. Follow
`docs/GPU_TRAINING.md` or use `gpu_package/colab_training.ipynb`. The main steps are:

```bash
python data/prepare.py sc
python data/prepare.py fsc
python -m src.wakeword.train --run_name wakeword
python -m src.encoder.distill --stage teacher
python -m src.encoder.distill --stage student
python -m src.encoder.train_exits --encoder checkpoints/student/encoder.pt --tag distill
python -m src.baselines.naive
python -m src.encoder.eval_exits --lams 1 2 5 10 --int8 5 10
```

## Datasets

- Google Speech Commands v2 for the wake word.
- Fluent Speech Commands for the intents (action, object, location).

Both have their own terms of use. Download them yourself with the scripts in `data/`.

## Our own recordings and the wake word sweep

Each of us records about 30 "marvin" clips and 10 clips of each command phrase (the phrase list and labels are in
`data/record_own.py`). Audio stays out of git (`data/own/` and `data/prepared/` are ignored).

```bash
python data/record_own.py --list_devices              # find the mic, then add --device N below if needed
python data/record_own.py --speaker <name>            # 30 wake clips, then 130 command clips; q quits, rerun resumes
python -m src.wakeword.sweep --own_wake data/own/wake --noise_wav <room noise from the Pi mic>.wav
python -m src.encoder.eval_exits --lams 10 --int8_only --splits own                  # deployed thresholds
python -m src.encoder.eval_exits --lams 10 --int8 10 --splits valid test own         # thresholds from valid
```

Wake clips go to `data/own/wake/<name>_NNN.wav`, commands to `data/own/<name>/NNN.wav` with one row each in
`data/prepared/fsc_own.csv`. To pool everyone's recordings, copy each person's `data/own/<name>/` folder and
append their csv rows (without the header) to one `fsc_own.csv`; the paths are relative to the repo root.
The sweep writes `sweep.csv`, `sweep.png` and `chosen.txt`; `eval_exits` writes `by_speaker.csv`, `by_phrase.csv`
and `per_clip.csv`, all in a new `results/` folder.

## AI use

AI was used in this project. Claude (Claude Sonnet 5.5) helped write the code, tests and docs, see `docs/AI_USE.md`.
Short notes on how each module works are in `docs/notes.md`.

## Licence

MIT, see `LICENSE`.
