# Notes (study these before the presentation)

## Features (`src/audio/features.py`)
Audio is 16 kHz mono. We make an 80 bin log mel spectrogram the same way Whisper does (hann window, 400 point fft,
hop 160, log10, clip to max minus 8, then scale). The clip is padded or cropped first, so 4 s gives 400 frames and
1 s gives 100 frames. It is plain numpy so the same code runs on the laptop and the Pi.

## Mic (`src/audio/mic.py`)
A ring buffer keeps the newest 2 s of audio and overwrites the old audio. The VAD says "speech" when the frame
rms is above a threshold, and keeps saying it for a few frames after (hangover) so we do not cut words off.

## Encoder (`src/encoder/student.py`)
Our own Whisper style encoder: two convs, fixed sinusoidal position embeddings, then pre layer norm transformer
blocks. Names match Hugging Face so pretrained tiny and base weights load. Whisper wants 30 s (1500 positions) but
we only feed 4 s, so we only keep the first 200 positions. Layers are numbered from 1 to match the exit numbers.

## Naive baseline (`src/baselines/naive.py`)
Full 4 layer FP32 tiny encoder, mean pool over time, three linear classifiers (action, object, location). It uses
the same 4 s window as the real system, so the comparison is about exits and int8, not input length.

## TFLite export (`src/export/tf_encoder.py`)
PyTorch to TFLite tools like ai-edge-torch do not run on Windows, so we rebuilt the encoder pieces by hand in plain
TF ops, with the weights copied from the PyTorch state dict. Tests check that PyTorch and TFLite agree. Conv uses
explicit padding because TF "same" padding with stride 2 pads unevenly and would not match PyTorch.

## Measurement (`src/measure/`)
Latency: warmup runs, then timed runs, we report mean, p50, p90, p99. Memory: a thread polls RSS while the model
runs and we keep the peak. Energy: if there is no INA226 we write "not measured", never a guess. Every CSV gets the
git hash and device info (governor, temperature on the Pi).

## Actuators (`src/actuators/`)
The registry lists devices, allowed actions and value ranges (thermostat 16 to 30). The client checks every command
against it before publishing to MQTT, so a bad command never leaves the program. The mock broker has the same
`publish` call so tests need no network. BLE is not written yet.

## Wake word (`src/wakeword/`)
Small DS-CNN (depthwise separable convs). Training order: fp32 with batchnorm, fold batchnorm into the convs, then
QAT fine tuning. QAT here is our own: weights and activations are rounded to the int8 grid in the forward pass, and
the backward pass pretends the rounding did not happen (straight through estimator). Then TFLite converts to a full
int8 file using calibration data. Caveat: TFLite picks its own activation scales during conversion, so the QAT
scales are not copied over exactly. QAT just makes the weights tolerant to rounding.

## Distillation (`src/encoder/distill.py`)
Teacher is Whisper base fine tuned on FSC. Student loss = task cross entropy + KL between softened logits (temperature
T, multiplied by T squared so the gradient size does not depend on T) + MSE between projected student hidden states
and teacher hidden states at matched layers (student 2, 3, 4 with teacher 2, 4, 6). The no distillation run uses the
same seed and budget but only the task loss.

## Exits, loss and policy (the novel part)
- `exits.py`: after layer 2, 3 and 4, mean pool the hidden state and run small heads: action, object, location,
  slot (thermostat setpoint class) and a decision head with three outputs ACT, CONTINUE, REJECT. The last exit gets
  its CONTINUE logit set to a huge negative number because there is nothing left to run.
- `loss.py`: at each exit, cost of ACT is 0 if the intent is right and lambda if wrong, REJECT costs 1, CONTINUE costs
  a small fixed price (0.2). "Right" is the product of the probabilities the intent heads give to the true labels,
  so it is soft and gradients reach the intent heads. The decision loss is the expected cost: sum of decision
  probability times cost. With lambda = 1 a wrong act and a reject cost the same. With lambda = 10 a wrong act is
  ten times worse than asking the user to repeat. This is also added to normal cross entropy so the intent heads
  learn early. Exit losses are summed with weights, and the last exit teaches the earlier ones with a KL term.
- `policy.py`: go through exits in order. ACT if p(ACT) is over the exit threshold. Otherwise, at the last exit,
  REJECT. At earlier exits, REJECT if p(REJECT) is over its threshold, else CONTINUE. The function that runs an
  exit is only called when we get there, which is what makes the later segments never run.

## Segmented runtime (`src/export/segments.py`, `src/runtime/segmented.py`)
The encoder is exported as three int8 TFLite files: frontend plus layers 1 and 2 plus exit 1 heads, layer 3 plus exit
2 heads, layer 4 plus exit 3 heads. Python hands the hidden state from one file to the next (dequantize then
requantize, because each file has its own scale). `SegmentedEncoder.exit_fn(k)` runs segment k only when the policy
asks, and each segment counts its calls so a test can prove the later ones never ran. The CONTINUE mask for the
last exit is applied in Python after the model, not inside it, because a -10000 logit would ruin the int8 range.

## Pipeline (`src/runtime/pipeline.py`)
Wake word on the last 1 s of the ring buffer every 0.25 s. When it fires, record up to 4 s until the VAD says speech
stopped, make features, run the policy, map labels to a command, check the registry, send over MQTT.

## Resume saving (`src/encoder/ckpt.py`)
Long runs on Colab can get cut off. After every epoch we save the model weights, the optimizer state and the number of finished epochs. With `--resume` the script loads that file and carries on from the next epoch, so a disconnect costs at most one epoch. The file is written to a temp name and then renamed, so a crash while saving cannot break the last good copy. A finished lambda in `train_exits` just loads its saved state and has nothing left to train.

## Scope: lights only (changed 2026-11-05)
The registry now has three devices: kitchen, bedroom and living room lights, each with on and off. Everything else the model can hear (music, heat, shoes, curtains) maps to no device, so the registry rejects it and nothing is sent. FSC has no "living room", and its "turn on the lights" has location "none". So "no room said" maps to the living room (the default room). Saying "living room" out loud is not in FSC, so the model has not heard it. The washroom has no light in the registry, so it is rejected.


## Wake word first result and fix (2026-11-06)
First GPU run: test accuracy 98.76% fp32 and 98.68% int8, model 70.5 KB fp32 and 33.2 KB int8, false reject 6.7%. But false accepts on held out background noise were about 1577 per hour (fp32) and 2118 per hour (int8), roughly 11% of noise windows. Cause: the "other" class was only spoken words, so the model never saw noise only or silent windows as negatives, and the live pipeline checks exactly those windows every 0.25 s. Fix: `noise_neg_frac` adds noise only and near silence windows as label 0. The first run's CSV is kept as a negative result. Caveat on the metric: the held out noise is only the last 20% of six short noise files (a bit over a minute), windows overlap, so the per hour number is a rough upper bound.

Second run, with noise only negatives (`noise_neg_frac` 0.25): test accuracy 99.34% fp32 and 99.35% int8, false reject 7.2% for both, int8 still 33.2 KB. False accepts per hour on held out noise dropped from 1577 to 135 (fp32) and from 2118 to 90 (int8). The held out noise is only about 80 s, so these are 3 and 2 windows. The fp32 vs int8 difference is not meaningful, and 90 to 135 per hour is still a lot. Next: sweep the threshold, and measure false accepts on a long recording of the real room with the Pi microphone. Results folders: `20261106_073323_wakeword` (first run) and `20261106_080645_wakeword` (second run).

## Exit evaluation on the real model (2026-11-06, `src/encoder/eval_exits.py`)
Thresholds are picked on valid (grid of act thresholds, cost = lambda * false action rate + reject rate) and then reported on test. Valid is much harder than test (valid has only 10 speakers): the naive baseline gets 94.0% intent on valid but 98.8% on test, so do not compare valid and test numbers with each other. The placeholder thresholds in the config were far too loose, the tuned ones are about 0.98 to 0.99.

Test set (3793 clips), false action rate / reject rate / mean exit (1 = after layer 2, 3 = after layer 4):
- naive FP32 baseline, no exits, no reject: 1.24% wrong, mean exit 3 (all layers)
- lambda 1, early exit: 2.53% / 0.03% / 1.00
- lambda 2, early exit: 2.14% / 0.08% / 1.07
- lambda 5, early exit: 1.27% / 1.13% / 2.58 (no reject: 1.48% / 0 / 2.58)
- lambda 10, early exit: 0.92% / 0.66% / 2.74 (no reject: 1.16% / 0 / 2.56)
- lambda 10, full encoder only (exit 3, never stop early): 0.90% / 0.74% / 3.0

So small lambda gives a big compute saving (stops at layer 2) but about 2x the wrong actions. Large lambda gives roughly the same wrong action rate as the full encoder while running about 0.3 to 0.4 fewer exits on average. Reject removes about 0.2 points of wrong actions at lambda 5 and 10, that is about 9 clips out of 3793, single seed, so it is a small effect and I would not oversell it.

int8 check on test (3793 clips): fp32 TFLite matches PyTorch to about 1e-6 in the logits. int8 segments agree with PyTorch on the full intent for 99.2 to 99.8% of clips per exit, decision head argmax agrees on 99.4 to 100%. With the same thresholds the int8 policy gives wrong action 1.29% (lambda 5) and 1.03% (lambda 10) vs 1.27% and 0.92% in fp32, a loss of 0 to 0.1 points, within noise for this test size. Size: 8.3 MB int8 vs 31.4 MB fp32 for the three segments. Latency on the Pi 4 is not measured yet.

## Prior method: QUADS style (`src/baselines/quads.py`)
QUADS (Interspeech 2025) shrinks a Whisper encoder SLU model by alternating two kinds of epochs. A distill epoch trains the student with cross entropy plus an L1 loss between pooled teacher and student encoder outputs. A quantize epoch gives every weight matrix a k-means codebook (2^bits centroids), and after every optimizer step each centroid is moved to the mean of the weights in its cluster and the weights are snapped to the centroids. The run ends with quantize epochs only. Our version uses the same idea with our whisper tiny student, our FSC finetuned whisper base teacher, three heads and 4 s input, at 8 and 4 bits. Weights stay fp32 in memory, so it saves storage but not compute: on the Pi it runs like the naive FP32 baseline, which is why we also export `quads_*bit_fp32.tflite` to time it. Three honest notes: the paper does not give the L1 weight (their repo uses 1e-6, which makes the teacher almost irrelevant, we use 0.1, a sweep is possible); in the repo's epoch lists, epochs 16 to 20 do nothing; accuracy dips after each distill epoch because the weights get re-snapped, and the next quantize epoch recovers it, so the schedule must end on quantize epochs.

## Early exit bench, laptop dry run and Pi 4B measurements (Jaideep, 2026-12-02)
`src/measure/bench_exits.py` (A5.3) runs the real clips through three systems with the same features: early exit + reject (policy thresholds), full encoder + reject (exits 1 and 2 switched off with a threshold no probability can reach) and the naive fp32 model. Per clip it records the exit, the decision, whether the command was right and the encoder time (median of 5 timed runs after 2 warmups, using `measure_latency`). `src/measure/run_suite.sh` runs bench.py for every model 3 times plus bench_exits for lambda 10 and 5, with run names `<tag>_bench_<model>_s<k>`, so the laptop and Pi runs line up. `configs/device_laptop.yaml` makes the laptop csvs say `target=laptop`.

On the laptop (x86) the int8 segments are slower than the same segments in fp32. Papers show the same thing on x86 without fast int8 instructions, so it says nothing about the Pi. On the 200 clip subset the exit after layer 2 never fired, so early exit only saves layer 4 for some clips (about 7% of the MACs at lambda 10).

The Pi 4B numbers are measured with the same suite on the Pi (`run_suite.sh pi4`, performance governor, 3 sessions, temperature and throttle flags logged). `src/measure/summarize_pi4.py` builds the summary tables from those CSVs only. It also counts the MACs of each segment (formula checked against QUADS: 18.47 vs 18.48 GMAC at 30 s) so the table can show the throughput the Pi really reaches. An earlier version estimated Pi times from published benchmarks of other models; it was removed once the real numbers existed (it is in the git history).

`data/make_placeholder_audio.py` makes synthetic placeholder audio (Piper TTS, 904 voices, simulated distance, echo and noise) with the `147_0_` prefix, so the wake word and own voice code can be built before the real recordings exist. These files never go into results.

Laptop tip: on a laptop with an NVIDIA GPU but no CUDA libraries, TensorFlow tries the GPU during TFLite conversion and `test_baseline.py::test_tflite_matches_pytorch` fails ("Error loading CUDA libraries") while `test_export.py` hangs. Hide the GPU: `CUDA_VISIBLE_DEVICES=-1 python -m pytest -m "not device and not gpu"` (86 passed, 3 skipped in about 20 s).

## Runtime without torch (2026-12-02)
`src/encoder/exits.py` imports torch, and the runtime only needed its four decision constants, so importing the pipeline or bench_exits loaded all of torch (279 MB RSS after import on the laptop, against 28 MB without it). The constants are now in `src/encoder/decisions.py` (no torch), `exits.py` re-exports them for training code, and `tests/test_runtime_no_torch.py` checks that the runtime modules import neither torch nor tensorflow. On the Pi, torch is not installed, so before this change `bench_exits.py` and the live pipeline would have crashed there.

`python -m src.runtime.pipeline ... --dry_run` runs the live pipeline with a printed in-memory broker instead of MQTT, so the whole system (mic, wake word, encoder, policy, registry check) can be tried on a laptop without mosquitto.

## GPIO listener and steadier live loop (2026-12-03)
`python -m src.actuators.gpio` starts the MQTT listener (A5.1): it subscribes to `home/+/set`, runs every message through the registry check and sets the LED on GPIO 18; each message is logged ("kitchen_lights on" or "rejected ..."). The message handling is in `handle_message`, so it is tested without a broker or GPIO. The live loop had two problems on the Pi (see `results/pi_problems.md`): room hiss sat at the speech threshold, and a false wake inside a command restarted the loop at once. Now the pipeline measures 1.5 s of room noise at start and sets the speech threshold to 3x the median frame rms (never below the config value, never above 0.04), and after each command it waits `--cooldown` seconds and clears the ring buffer, so the wake word needs a fresh second of audio.

## One state per room light (2026-12-03)
`GpioActuators` keeps an on/off state for each room light (`state`) and a pin per room from `room_led_pins` in `configs/device.yaml`. A room set to null uses the shared `led_pin` (18), so today all three rooms drive the one demo LED, which follows the last command. Wiring one LED per room later only needs three pin numbers in the config. The listener logs every command with the state of all rooms, e.g. `kitchen_lights on  | kitchen=on bedroom=off livingroom=off (pins 18/18/18)`.

## Live loop output and session log (2026-12-03)
- The LED listener publishes the room states on `home/status` (retained) after every command. The pipeline waits up to 1 s for it and prints `LED confirmed by listener: kitchen=ON bedroom=off livingroom=off`, or says the listener did not answer. With `--dry_run` an in-memory listener with fake LEDs answers instead.
- Every live run writes `results/<YYYYmmdd_HHMMSS>_live_session/`: `timeline.txt` (every wake check every 0.25 s with seconds of audio in the buffer and p(marvin), checks above the threshold marked `<<< ABOVE`, then the command, LED state, cooldown and buffer clear), `wake_log.csv`, `events.csv` and `session.wav` (git ignores the wav). `--no_log` turns it off.
- `--replay file.wav` plays a 16 kHz wav into the live loop in real time instead of the mic, so a recorded session can be rerun with other thresholds or cooldowns.
- First replay of a real Pi take (gain 71 %): the wake word fired on "turn off the bedroom lights" (p 0.60, threshold 0.5) and the tail was heard as "bedroom lights on". After a real "marvin" listening stopped after 1.0 s because the command had not started yet. Both are tuning items: `--wake_thresh` and the 1 s "speech over" grace in `run_live`.

## Beep on the wake word and the two demo scripts (2026-12-03)
- `src/audio/beep.py` plays a 140 ms rising beep on the default output (the AB13X usb earphone on the pi) from a background thread with its own output stream. Checked on the pi with the mic stream open: no capture gaps or overflow flags, the beep leaks into the mic at about 0.004 rms, under the 0.01 speech threshold.
- `scripts/marvin_practice.sh` (`src.runtime.marvin_practice`): wake word only. Beeps when "marvin" is accepted, prints near misses (p 0.2 up to the threshold), logs every check to `results/<stamp>_marvin_practice/`.
- `scripts/live_demo.sh`: the full pipeline with `--beep` and `export/lam10`. Needs the LED listener (`python -m src.actuators.gpio`) in another terminal.

## Green and red status LEDs (2026-12-06)
Five LEDs in total: the three room LEDs (kitchen GPIO 17, bedroom 27, living room 18) show each light's on/off state, and two status LEDs show events. Green (GPIO 22, pin 15) blinks 3 times when the wake word is heard; red (GPIO 23, pin 16) blinks 3 times when a command is rejected: the exit policy said REJECT, the intent is not a device we have, or the registry blocked it. The pipeline does not touch GPIO itself. It publishes `{"event": "wake"}` or `{"event": "reject", "why": ...}` on `home/indicator`, and the LED listener (`src.actuators.gpio`, which already owns the pins) blinks the LED in the background (`StatusLeds`). The listener also blinks red when it refuses a `/set` message. A null pin means that LED is not wired and nothing blinks; a status pin that is also a room pin is refused at start. `indicate()` never raises, so a missing broker cannot stop the voice loop. `scripts/led_test.sh` (it replaces `2LED_test.sh`) checks all five LEDs, then starts the live demo. `marvin_practice --led` now lights the green LED.
Pins live only in `configs/device.yaml` (`actuators.gpio`); the scripts no longer print hard-coded pin numbers. `python -m src.actuators.gpio --pins` prints the wiring from the config (`wiring_table()`), and `led_test.sh` / `live_demo.sh` print it at start and pass `DEVICE_CFG` on as `--device_cfg`. The listener reads the pins once when it starts, so restart it after a rewire.

## Paired tests between two systems (`src/encoder/paired_test.py`, 2026-12-06)
Two rates like 2.1% vs 2.4% wrong actions can differ just by luck, so this checks if a gap is real. Both systems are scored on the same test clips, so the test is paired: it reads the `per_clip.csv` that `eval_exits` writes for every reported split and matches clips by path. `--a_where` / `--b_where` pick one system out of the file (for example `lambda=10 policy=early_reject` vs `lambda=10 policy=full_reject`), and `--b` can point at another run's file (distill vs nodistill, seed 1 vs seed 2).
- McNemar (exact): only clips where the two systems disagree count. If there were no real difference, "only a was wrong" and "only b was wrong" would be equally likely, like a coin flip, so it is a binomial test with p = 0.5. Written with `math.comb`, no scipy. Done for wrong actions and for rejects.
- Bootstrap: resample the clips with replacement 10000 times and take the 2.5 and 97.5 percentiles of the mean of (b minus a). That gives a 95% CI for the difference in wrong rate, reject rate, mean exit and cost (lambda * wrong + reject). If the CI does not cross 0, the difference holds up.
- Limit: FSC test clips come from a handful of speakers and our prepared csv does not keep the speaker id, so clips are treated as independent. The CIs are a bit too narrow because of that.

## Compute term in the threshold pick (2026-12-06)
`eval_exits` picks the act threshold on valid by the cost `lam * wrong + reject`. In that cost running more layers is free, so at lambda 10 it always took the safest threshold (0.99) and only 26% of test clips stopped at layer 3. Now the cost also has `compute_cost * (mean_exit - 1)`: every extra layer costs a bit, measured in rejects. `policy.compute_cost: 0.1` means running one more layer on every command is as bad as rejecting 1 in 10. Lambda stays 10 and nothing is retrained; only the threshold changes, and the Pi reads it from `policy.act_thresh`, so no new segments are needed. `--compute_cost 0` gives the old pick.
- Lambda 10, seed 0, test: the pick moves from 0.99 to 0.98 (any compute_cost from 0.02 to 0.2 gives 0.98). Stops at layer 3 go from 26% to 44%, mean exit 2.74 to 2.56, encoder time on the Pi about 148 to 142 ms. Wrong actions 0.92% to 1.03% (paired: 5 vs 1 clips, McNemar p = 0.22, not significant), rejects 0.66% to 0.37% (p = 0.001).
- So we trade a small, not significant rise in wrong actions for more early exits and fewer rejects. 1.03% is just over the 1% target in the proposal; we report that.
- Exit 1 (layer 2) still never acts, at any threshold down to 0.5. In training, `continue_cost: 0.2` with lambda 10 means acting only beats continuing when the exit is more than 98% sure the intent is right, and layer 2 almost never is. Getting layer 2 to act would need a retrain with a higher continue_cost, not a threshold change.
