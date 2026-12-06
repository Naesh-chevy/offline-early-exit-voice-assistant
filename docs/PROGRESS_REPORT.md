# Progress report: Raspberry Pi 4B bring-up, measured results and live demo (2026-12-02, updated 2026-12-03)

Role A (device). Branch `laptop-and-pi4b-bench`. This replaces the earlier Pi 4 projections with numbers measured
on the Pi. Older status: `docs/milestones.md` (2026-11-03).

## Status

| Item | Status |
|---|---|
| Pi flashed, on Wi-Fi, SSH, mosquitto (PI_SETUP §1–4) | ✅ |
| venv + ai-edge-litert on Python 3.13 (§5) | ✅ (cp313 aarch64 wheel; no 3.11 fallback needed) |
| Models, labels, 200 FSC clips, QUADS model (§6) | ✅ |
| Microphone (§7) | ✅ records; 48 kHz-only USB mic needs the ALSA fix in §7 |
| Tests on the Pi | ✅ 41 passed, 3 skipped (datasets), 0 failed |
| Benchmarks A6 + A5.3 | ✅ measured, see below |
| Live pipeline | ✅ correct on 5/5 recorded commands after lowering the mic gain (2026-12-03); live voice → LED run still to do |
| LED wiring, GPIO listener (A5.1) | ✅ one LED on GPIO 18; listener switches it on MQTT messages and reports the room states back |
| Wake word beep, practice and demo scripts, session logs | ✅ 2026-12-03, see "Live demo bring-up" |
| Phone hotspot as second Wi-Fi (NetworkManager profile, lower priority than home Wi-Fi) | ✅ tested 2026-12-03: joined, 0 % ping loss, switched back |
| Green (wake) and red (reject) status LEDs in code, config and tests; `scripts/led_test.sh` checks all five LEDs | ✅ code 2026-12-06; wiring on the Pi still to do |
| One LED per room wired, systemd (A5.2), energy, demo video | ⏳ next |

## Setup in short (and why)

- **Raspberry Pi OS Lite 64-bit (Trixie).** No desktop, so less background RAM and CPU noise in the measurements.
  64-bit is needed for the `ai-edge-litert` wheels.
- **Flashed by script, headless (cloud-init).** User `pi147`, hostname `ee-pi`, SSH key only, home Wi-Fi.
  The image was streamed to the card (the laptop had too little free disk space) and its SHA-256 checked.
- **No torch or tensorflow on the Pi.** The runtime does not need them, and torch would add about 250 MB to the
  measured memory.
- **Mic fix in ALSA, not in the code.** `~/.asoundrc` makes the default device resample to 16 kHz mono
  (`docs/PI_SETUP.md` §7). The repo code stays device-independent.
- **Controlled benchmarks.** Performance governor, nothing else running, tmux, 3 sessions with 60 s cooling,
  temperature, throttle flags and clock logged every 10 s.

## Tests

| Where | Command | Result |
|---|---|---|
| Laptop | `CUDA_VISIBLE_DEVICES=-1 pytest -m "not device and not gpu"` | 94 passed, 3 skipped |
| Pi 4B | torch-free test files (`test_actuators test_configs test_data test_mic test_pipeline test_summary_pi4 test_runtime_no_torch`), device tests included | 41 passed, 3 skipped |

`pytest -m device` cannot collect on the Pi: 10 test files import torch at module level. The device tests in
`test_export.py` and `test_measure.py` therefore can't run there yet (fix: `pytest.importorskip("torch")`).
Details in `results/pi_problems.md`.

## Measured results

### Early exit on the 200-clip FSC test subset (bench_exits.py on the Pi)

| System | λ | wrong action | reject | exits 1/2/3 | encoder mean ms | features p50 ms | laptop encoder ms |
|---|---|---|---|---|---|---|---|
| early_exit_reject | 10 | 0.0% | 1.5% | 0/60/140 | 147.6 | 11.4 | 19.4 |
| full_encoder_reject | 10 | 0.0% | 2.0% | 0/0/200 | 157.6 | 11.4 | 20.8 |
| naive_fp32 | – | 0.5% | 0.0% | 0/0/200 | 191.9 | 11.4 | 13.6 |
| early_exit_reject | 5 | 1.0% | 0.5% | 0/99/101 | 150.1 | 15.2 | 19.7 |
| full_encoder_reject | 5 | 1.0% | 1.0% | 0/0/200 | 172.4 | 15.2 | 22.6 |
| naive_fp32 | – | 0.5% | 0.0% | 0/0/200 | 193.4 | 15.2 | 13.6 |

### Per model (bench.py, 100 runs, median over 3 sessions)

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

### What the numbers say

- **int8 speedup on the Pi is modest: 1.2×.** λ=10 int8 encoder 157.6 ms against 191.9 ms for fp32. The
  Cortex-A72 has no int8 dot-product instruction. On the x86 laptop the same int8 segments are *slower* than fp32,
  so the laptop could not predict this.
- **Early exit saves 6.3% of encoder time** at λ=10 (147.6 vs 157.6 ms), at the same wrong-action (0.0%) and reject
  (1.5%) rates. Exit 1 never fires on these clips. Exit counts 0/60/140 on the Pi vs 0/61/139 on the laptop: one clip
  exits at a different layer because the ARM and x86 int8 kernels differ slightly.
- **Real-time:** one command costs about 159 ms of compute (11.4 ms features + 147.6 ms encoder). The wake word takes
  3.4 ms per 1 s window, run every 250 ms (1.4% of wall-clock time).
- **Memory:** peak RSS at most 113 MB (fp32 encoder); int8 segments 57–62 MB.
- **Open question:** the λ=10 seg3 file runs in 33.4 ms, λ=5 seg3 in 45.1 ms, although both graphs have the same
  ops and shapes. Not explained yet.
- **QUADS 8-bit** keeps fp32 weights in memory, so it runs like the naive model (192.9 ms): it saves storage, not compute.
- **Energy:** not measured (no INA226 or USB-C power meter yet).

### Thermal (SentriPi case, no fan)

- Idle 43–45 °C cold, 50–53 °C after load.
- Per-model suite: session peaks 65.2 / 73.5 / 75.4 °C. The 60 s pause only cools it 9–10 °C, so each session
  starts hotter.
- bench_exits (about 28 min of continuous load): settles at 75–79.8 °C, **peak 79.8 °C**, 0.2 °C below soft
  throttling. Throttle flags stayed `0x0` and the clock stayed at 1.8 GHz in all 228 samples.
- Cooling from 63 to 50 °C took about 28 minutes. Start runs below 60 °C (PI_SETUP §8).
- Temperature had no visible effect on latency below throttling: int8 within 1%, fp32 within 3.5% with no trend.
- **A heatsink or fan is needed** for longer runs and the demo.

## Live microphone test

The live pipeline (`python -m src.runtime.pipeline --seg_dir export/lam10`) runs end to end on the Pi. With a USB
earphone mic, the first run produced 119 decisions for about 9 spoken commands (117 reject, 2 act on
"decrease volume", which the registry blocked).

- **Runtime is correct:** the same Pi pipeline is confident and correct on recorded FSC clips (20/20).
- **Wake word works:** 0.97–1.00 on each spoken "marvin", at most 0.03 on room silence.
  One false trigger inside a command (0.69–0.96).
- **Encoder unsure on this mic:** it always hears "lights", but on/off and room are unreliable. λ=10 rejects all three
  test commands. λ=1 acts on all three and is wrong on two (it would switch the bedroom light *on* for "turn off").
  Normalising the level to the FSC average changed nothing, so the cause is the mic's sound and noise, not its gain.
- **Loop issue:** room hiss (RMS ≈ 0.008) sits at the VAD threshold (0.01). Every capture runs the full 4 s, and a false
  wake trigger restarts the loop.

## Live demo bring-up (2026-12-03)

### Microphone gain
The USB earphone mic (AB13X) was at full capture gain (+32 dB). Two takes were recorded on the Pi; each
utterance was cut out and run through the wake word and all three exits:

| Take | Mic gain | Clipping | Commands correct |
|---|---|---|---|
| 1 (unprompted) | 100 % (+32 dB) | yes (peak 1.0) | 0 of 2 heard utterances; both rejected |
| 2 (prompted, mic about 10 cm away) | 71 % (+22 dB) | none (peak 0.48) | 5 of 5 |

Take 2, one phrase every 4 s: "turn on the lights", "turn off the lights", "turn on the kitchen lights",
"turn off the bedroom lights" and "lights on" were all ACT with the right intent (two at exit 2, three at exit 3).
"marvin" alone scored p(marvin) = 1.00. The gain is stored with `sudo alsactl store`, so it survives a reboot.
The bad results on 2026-12-02 were most likely clipping at full gain plus distance from the mic.

### What was added
- **LED listener reports back.** `python -m src.actuators.gpio` applies `home/<device>/set` and then publishes all
  room states on `home/status` (retained). The live loop waits up to 1 s for it and prints
  `LED confirmed by listener: kitchen=ON bedroom=off livingroom=off`, or that the listener did not answer.
- **One on/off state and pin per room light.** `room_led_pins` in `configs/device.yaml`; `null` means the room uses the
  shared `led_pin` (18). Today all three rooms drive the one LED, which follows the last command.
- **Beep on the wake word** (`src/audio/beep.py`), played on the earphone on its own output stream from a background
  thread. Checked on the Pi with the mic open: no capture gaps or overflow flags; the beep reaches the mic at about
  0.004 rms, under the 0.01 speech threshold.
- **Two scripts:** `scripts/marvin_practice.sh` (wake word only: beep on acceptance, near misses printed) and
  `scripts/live_demo.sh` (full pipeline with the beep).
- **Session log** for every run: `results/<YYYYmmdd_HHMMSS>_live_session/` (or `_marvin_practice/`) with
  `timeline.txt` (every wake check each 0.25 s with buffered seconds and p(marvin), checks above the threshold marked,
  then command, LED state, cooldown and buffer clear), `wake_log.csv`, `events.csv` and `session.wav`.
- **Replay:** `--replay file.wav` plays a recording into the live loop instead of the mic, so a session can be rerun
  with other thresholds.

### Known issues (from replaying take 2 through the live loop)
- **False wake on a command:** "turn off the bedroom lights" scored p(marvin) = 0.60 (threshold 0.5). The loop then
  heard only the tail and sent `bedroom_lights on`, the wrong action.
- **Command cut short after the wake word:** listening stops 1.0 s after the wake if no speech has started yet. With a
  pause after "marvin" the command is missed (rejected, 1.0 s heard).
- Workaround for the demo: say "marvin, turn on the kitchen lights" as one phrase.

## What the system acts on

Only light commands are acted on. The encoder outputs Fluent Speech Commands labels (action, object, location). There is
no transcript: the Whisper tiny encoder runs without its decoder, and heads after layers 2, 3 and 4 classify the intent
directly. `intent_to_command()` in `src/actuators/registry.py` maps the labels to a device:

| Spoken (examples) | action / object / location | Command |
|---|---|---|
| "turn on the kitchen lights" | activate / lights / kitchen | `kitchen_lights on` |
| "turn off the kitchen lights" | deactivate / lights / kitchen | `kitchen_lights off` |
| "turn on the bedroom lights" | activate / lights / bedroom | `bedroom_lights on` |
| "turn off the bedroom lights" | deactivate / lights / bedroom | `bedroom_lights off` |
| "turn on the lights", "lights on" | activate / lights / none | `livingroom_lights on` |
| "turn off the lights", "lights off" | deactivate / lights / none | `livingroom_lights off` |

Everything else is refused after the model, e.g. washroom lights (no such device), lamp, music, heat, volume.

- **Defined in** `src/actuators/registry.py`: `DEVICES` (devices and allowed actions), `ACTION_MAP` (label pair to
  action), `DEFAULT_ROOM = "livingroom"` (a command with no room). Pins: `room_led_pins` in `configs/device.yaml`.
- **Changeable without retraining:** any device built from the model's labels. Actions: activate, deactivate,
  increase, decrease, bring, change language. Objects: lights, lamp, heat, music, volume, juice, newspaper, shoes,
  socks, languages. Locations: kitchen, bedroom, washroom, none. Example: add `washroom_lights` to `DEVICES`.
- **Needs retraining:** any word outside these labels ("living room", "garage", "fan").

## Polishing (come back to these)

1. Wake threshold: tune `--wake_thresh` from the `wake_log.csv` files (false wake at 0.60 on "bedroom"; real
   "marvin" 0.83–1.00). Possibly require two consecutive checks above the threshold.
2. Listening window: make the 1.0 s "speech over" grace after the wake word a flag, so a short pause after the beep
   does not cut the command.
3. Cooldown and buffer: tune `--cooldown` (1.0 s) and the practice pause (0.5 s) from the session timelines.
4. Commands: decide whether to add washroom lights or the lamp (registry edit plus one more LED).
5. One LED per room: wire GPIO 17 and 27 (set in `room_led_pins`), plus green GPIO 22 and red GPIO 23
   (`status_led_pins`); check with `scripts/led_test.sh --check`.
6. Ignore the beep in the command recording, if a louder speaker ever makes it cross the speech threshold.

## Next steps

1. Live voice → LED run with `scripts/live_demo.sh`; check the timeline against what was said.
2. End-to-end command-to-light latency from the session log.
3. Heatsink or fan; energy with an INA226 or power meter; systemd services; demo video.
4. `pytest.importorskip("torch")` in the torch-importing test files.

## Reproduce

```bash
# on the Pi (PI_SETUP §8 first)
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
tmux new -s bench 'bash src/measure/run_suite.sh pi4 configs/device.yaml'
python -m src.measure.summarize_pi4
```

```bash
# live demo on the Pi (LED listener in a second terminal)
.venv/bin/python -m src.actuators.gpio
scripts/marvin_practice.sh          # wake word only, beep on "marvin"
scripts/live_demo.sh                # marvin + command -> LED, logs in results/<stamp>_live_session/
```
