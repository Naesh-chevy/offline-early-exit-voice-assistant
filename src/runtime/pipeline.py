"""On device pipeline: mic -> wake word -> segmented encoder + exit policy -> registry check -> actuator.

usage (on the pi): python -m src.runtime.pipeline --wake export/wakeword_int8.tflite --seg_dir export
laptop, no broker: python -m src.runtime.pipeline --seg_dir export/lam10 --device_cfg configs/device_laptop.yaml --dry_run
"""
import argparse
import time

import numpy as np
import yaml

from src.actuators.registry import intent_to_command
from src.audio.features import clip_features
from src.audio.labels import invert, load_label_maps
from src.encoder.decisions import ACT
from src.encoder.policy import run_policy
from src.runtime.segmented import SegmentedEncoder
from src.runtime.tflite_runner import Segment


class Pipeline:
    def __init__(self, wake: Segment | None, encoder: SegmentedEncoder, labels: dict, client, enc_cfg: dict,
                 audio_cfg: dict, wake_thresh: float = 0.5):
        self.wake, self.encoder, self.client = wake, encoder, client
        self.inv = {k: invert(v) for k, v in labels.items()}
        self.pol = enc_cfg["policy"]
        self.audio = audio_cfg
        self.wake_thresh = wake_thresh

    def indicate(self, event: str, why: str = "") -> None:
        """Green LED on the wake word, red LED on a rejected command (the listener blinks them)."""
        if hasattr(self.client, "indicate"):
            self.client.indicate(event, why)

    def wake_prob(self, wave_1s: np.ndarray) -> float:
        return wake_probability(self.wake, wave_1s, self.audio)

    def handle_utterance(self, wave: np.ndarray) -> dict:
        """Run the encoder + policy on one command clip and, if it acts, send the command."""
        a = self.audio
        t0 = time.perf_counter()
        mel = clip_features(wave, a["window_s"], a["n_mels"], a["n_fft"], a["hop"], a["sample_rate"])
        t_feat = time.perf_counter()
        self.encoder.start(mel)
        res = run_policy(self.encoder.exit_fn, self.pol["act_thresh"], self.pol["reject_thresh"])
        t_enc = time.perf_counter()
        info = {"decision": "act" if res.decision == ACT else "reject", "exit": res.exit_idx + 1,
                "feat_ms": (t_feat - t0) * 1000, "encoder_ms": (t_enc - t_feat) * 1000,
                "command": None, "sent": False, "why": ""}
        action, obj, loc = self.inv["action"][res.action], self.inv["object"][res.obj], self.inv["location"][res.location]
        info["heard"] = f"{action} / {obj} / {'no room' if loc == 'none' else loc}"   # the model's own labels
        if res.decision != ACT:
            info["why"] = "rejected, ask user to repeat"
            return info
        cmd = intent_to_command(action, obj, loc, res.slot + 16)   # slot class 0 = 16 C
        if cmd is None:
            info["why"] = f"{action} {obj} {loc} is not a device we have"
            return info
        info["command"] = cmd
        info["sent"], info["why"] = self.client.send(cmd)   # registry check happens inside send
        return info

    def run_live(self, mic, max_utts: int | None = None, listen_s: float = 4.0, cooldown_s: float = 1.0,
                 log=None, beeper=None) -> None:
        """Poll the ring buffer for the wake word, then record up to listen_s and handle it.

        After each command: wait cooldown_s, then clear the ring buffer, so the end of the command (or a false wake
        inside it) can't trigger the next round. The wake word needs a full second of fresh audio again.
        log (a SessionLog) gets every wake check and event; the terminal gets the wake, the result and the LED state.
        """
        sr, n_done = self.audio["sample_rate"], 0
        stamp = (lambda: f"[{log.now():7.2f} s] ") if log else (lambda: "")
        while max_utts is None or n_done < max_utts:
            time.sleep(0.25)
            if getattr(mic, "done", None) is not None and mic.done.is_set():   # replayed file is over
                break
            last = mic.ring.read_last(sr)
            if len(last) < sr:
                if log:
                    log.poll(len(last) / sr, None)
                continue
            p_wake = self.wake_prob(last)
            if log:
                log.poll(1.0, p_wake)
            if p_wake < self.wake_thresh:
                continue
            if beeper:
                beeper.beep()
            self.indicate("wake")
            print(f"\n{stamp()}WAKE  p(marvin)={p_wake:.2f}  -> listening for the command ...", flush=True)
            if log:
                log.event("wake", f"p={p_wake:.3f}", p_wake=round(p_wake, 3))
            mic.sink = []
            t0 = time.time()
            while time.time() - t0 < listen_s:
                time.sleep(0.1)
                if time.time() - t0 > 1.0 and not mic.speech:   # speech over
                    break
            wave = np.concatenate(mic.sink) if mic.sink else np.zeros(1, dtype=np.float32)
            mic.sink = None
            info = self.handle_utterance(wave)
            if not info.get("sent"):   # policy unsure, not a device we have, or blocked by the registry
                self.indicate("reject", info.get("why", ""))
            print(f"{stamp()}{describe(info, len(wave) / sr)}", flush=True)
            if log:
                log.event("command", describe(info, len(wave) / sr), **info)
            if info.get("sent") and hasattr(self.client, "wait_status"):
                st = self.client.wait_status(1.0)
                led = led_line(st, getattr(self, "led_pins", None))
                print(f"{stamp()}{led}", flush=True)
                if log:
                    log.event("led", led.removeprefix("LED").lstrip(": "), state=st)
            n_done += 1
            time.sleep(cooldown_s)
            mic.ring.clear()
            msg = f"cooldown {cooldown_s:.1f} s done, buffer cleared -> next wake check after 1.0 s of fresh audio"
            print(f"{stamp()}{msg}", flush=True)
            if log:
                log.event("buffer_cleared", msg, cooldown_s=cooldown_s)


def wake_probability(wake, wave_1s: np.ndarray, a: dict) -> float:
    """p(marvin) for the last second of audio."""
    mel = clip_features(wave_1s, 1.0, a["n_mels"], a["n_fft"], a["hop"], a["sample_rate"])
    logits = wake.run(mel.reshape(1, *mel.shape, 1))[0][0]
    e = np.exp(logits - logits.max())
    return float(e[1] / e.sum())


EXIT_NOTE = {1: "after layer 2, layers 3-4 skipped", 2: "after layer 3, layer 4 skipped", 3: "full encoder, no layer skipped"}
from src.actuators.gpio import BCM_TO_PHYSICAL  # noqa: E402  (one pin map, shared with the listener)


def describe(info: dict, seconds: float) -> str:
    """One line for the terminal and the log, e.g.
    'ACT at exit 2 (after layer 3, layer 4 skipped): kitchen_lights on, sent (encoder 84 ms, 1.9 s heard)'."""
    k = info.get("exit", "?")
    head = f"{info['decision'].upper()} at exit {k}" + (f" ({EXIT_NOTE[k]})" if k in EXIT_NOTE else "")
    t = f"(encoder {info.get('encoder_ms', 0):.0f} ms, {seconds:.1f} s heard)"
    heard = f"\n      model heard: {info['heard']}" if info.get("heard") else ""
    if info["decision"] != "act":
        return f"{head}: please repeat {t}{heard} (not sure enough)"
    if info.get("command") is None:
        return f"{head}: refused, {info.get('why', '')} {t}{heard}"
    c = info["command"]
    sent = "sent" if info["sent"] else f"not sent ({info['why']})"
    room = " (no room heard -> living room)" if info.get("heard", "").endswith("no room") else ""
    return f"{head}: {c.device} {c.action}, {sent} {t}{heard}{room}"


def led_line(state: dict | None, pins: dict | None = None) -> str:
    """'LED confirmed by listener:  kitchen=ON (GPIO 17, pin 11)  bedroom=off (GPIO 27, pin 13) ...'"""
    if state is None:
        return "LED: no answer from the LED listener in 1 s (is `python -m src.actuators.gpio` running?)"

    def where(d):
        if not pins or d not in pins:
            return ""
        g = pins[d]
        return f" (GPIO {g}, pin {BCM_TO_PHYSICAL[g]})" if g in BCM_TO_PHYSICAL else f" (GPIO {g})"
    rooms = "  ".join(f"{d.replace('_lights', '')}={'ON' if v == 'on' else 'off'}{where(d)}" for d, v in state.items())
    return f"LED confirmed by listener:  {rooms}"


if __name__ == "__main__":
    import glob

    from src.actuators.client import from_config as client_from_config
    from src.audio.mic import MicStream

    ap = argparse.ArgumentParser()
    ap.add_argument("--wake", default="export/wakeword_int8.tflite")
    ap.add_argument("--seg_dir", default="export")
    ap.add_argument("--labels", default="data/prepared/fsc_labels.json")
    ap.add_argument("--enc_cfg", default="configs/train_encoder.yaml")
    ap.add_argument("--device_cfg", default="configs/device.yaml")
    ap.add_argument("--dry_run", action="store_true",
                    help="no mqtt broker: validated commands are printed instead of sent (laptop testing)")
    ap.add_argument("--wake_thresh", type=float, default=0.5)
    ap.add_argument("--cooldown", type=float, default=1.0, help="seconds to wait after each command")
    ap.add_argument("--no_calibrate", action="store_true", help="keep vad_energy_thresh from the config as is")
    ap.add_argument("--no_log", action="store_true", help="no results/<stamp>_live_session/ folder")
    ap.add_argument("--beep", action="store_true", help="beep on the earphone / speaker when the wake word is heard")
    ap.add_argument("--replay", default=None, help="play this 16 kHz wav as the mic (testing without speaking)")
    args = ap.parse_args()
    dev = yaml.safe_load(open(args.device_cfg))
    enc_cfg = yaml.safe_load(open(args.enc_cfg))
    seg_paths = sorted(glob.glob(f"{args.seg_dir}/seg*_int8.tflite"))
    if args.dry_run:   # no broker: an in-memory listener with fake LEDs answers like the pi one
        from src.actuators.client import ActuatorClient
        from src.actuators.mock import MockBroker, simulated_listener
        broker = MockBroker()
        prefix = dev["actuators"]["mqtt"]["topic_prefix"]
        simulated_listener(broker, dev["actuators"]["gpio"], prefix)
        client = ActuatorClient(broker, prefix)
        client.watch_status()
    else:
        client = client_from_config(dev)
    pipe = Pipeline(Segment(args.wake, n_threads=dev["n_threads"]), SegmentedEncoder(seg_paths, dev["n_threads"]),
                    load_label_maps(args.labels), client, enc_cfg, enc_cfg["audio"], args.wake_thresh)
    from src.actuators.gpio import room_pins
    pipe.led_pins = room_pins(dev["actuators"]["gpio"])
    from src.runtime.session_log import SessionLog
    if args.replay:
        from src.audio.mic import FileMic
        mic = FileMic(dev["mic"], args.replay)
    else:
        mic = MicStream(dev["mic"])
    log = None
    if not args.no_log:
        mic.recording = []
    with mic:
        if not args.no_log:
            log = SessionLog(wake_thresh=args.wake_thresh, sample_rate=dev["mic"]["sample_rate"])
            print(f"session log: {log.dir}/", flush=True)
        try:
            if not args.no_calibrate:
                print("measuring room noise, stay quiet for 1.5 s...", flush=True)
                c = mic.calibrate_vad()
                print(f"room noise rms {c['noise_rms']:.4f}, speech threshold {c['vad_thresh']:.4f} "
                      f"(config {c['config_thresh']})", flush=True)
                if log:
                    log.event("calibration", f"noise rms {c['noise_rms']:.4f}, speech threshold {c['vad_thresh']:.4f}",
                              **c)
            print("listening... say 'marvin', then the command  (Ctrl+C to stop)", flush=True)
            beeper = None
            if args.beep:
                from src.audio.beep import Beeper
                beeper = Beeper(sample_rate=dev["mic"]["sample_rate"])
            pipe.run_live(mic, cooldown_s=args.cooldown, log=log, beeper=beeper)
        except KeyboardInterrupt:
            print("\nstopped", flush=True)
        finally:
            if log:
                log.close(mic.recording)
                print(f"saved {log.dir}/ (timeline.txt, wake_log.csv, events.csv, session.wav)", flush=True)
