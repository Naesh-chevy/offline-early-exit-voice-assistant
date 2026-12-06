import numpy as np
import yaml

from src.actuators.client import ActuatorClient
from src.actuators.mock import MockBroker
from src.runtime.pipeline import Pipeline

CFG = yaml.safe_load(open("configs/train_encoder.yaml"))
LABELS = {"action": {"activate": 0, "deactivate": 1, "increase": 2},
          "object": {"heat": 0, "lights": 1, "none": 2},
          "location": {"kitchen": 0, "none": 1, "washroom": 2}}


class FakeEncoder:
    """Stands in for SegmentedEncoder, always exits at exit 1 with the given labels."""

    def __init__(self, action, obj, loc, slot=6, p_act=0.99):
        self.out = {"action": np.eye(3)[action] * 9, "obj": np.eye(3)[obj] * 9, "location": np.eye(3)[loc] * 9,
                    "slot": np.eye(15)[slot] * 9, "decision": np.log(np.array([p_act, 0.005, 0.005]))}

    def start(self, mel):
        pass

    def exit_fn(self, k):
        return self.out


def make(enc):
    broker = MockBroker()
    return Pipeline(None, enc, LABELS, ActuatorClient(broker), CFG, CFG["audio"]), broker


def test_confident_light_command_reaches_actuator():
    pipe, broker = make(FakeEncoder(0, 1, 0))     # activate lights kitchen
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert info["decision"] == "act" and info["sent"] and info["exit"] == 1
    assert broker.messages == [("home/kitchen_lights/set", '{"action": "on", "value": null}')]


def test_no_room_said_goes_to_living_room():
    pipe, broker = make(FakeEncoder(1, 1, 1))     # deactivate lights, location none
    pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert broker.messages == [("home/livingroom_lights/set", '{"action": "off", "value": null}')]


def test_out_of_scope_command_sends_nothing():
    pipe, broker = make(FakeEncoder(2, 0, 1))     # increase heat, thermostat is out of scope
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert not info["sent"] and broker.messages == []


def test_reject_sends_nothing():
    pipe, broker = make(FakeEncoder(0, 1, 0, p_act=0.0))
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert info["decision"] == "reject" and not info["sent"]
    assert broker.messages == []


def test_unknown_device_is_blocked_by_registry():
    pipe, broker = make(FakeEncoder(0, 1, 2))     # lights in the washroom, no such device
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert not info["sent"] and broker.messages == []


class FakeMic:
    """Ring always has a second of audio until cleared; counts clears."""

    def __init__(self):
        self.speech, self.sink, self.cleared = False, None, 0
        mic = self

        class Ring:
            def read_last(self, n):
                return np.zeros(n, dtype=np.float32)

            def clear(self):
                mic.cleared += 1
        self.ring = Ring()


def test_live_loop_clears_buffer_after_each_command(monkeypatch):
    import src.runtime.pipeline as P
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    pipe, _ = make(FakeEncoder(0, 1, 0))
    monkeypatch.setattr(pipe, "wake_prob", lambda w: 0.99)
    handled = []
    monkeypatch.setattr(pipe, "handle_utterance", lambda w: handled.append(len(w)) or {"decision": "act"})
    clock = iter(range(0, 1000, 2))                  # each time() call moves 2 s on, so listening ends at once
    monkeypatch.setattr(P.time, "time", lambda: next(clock))
    mic = FakeMic()
    pipe.run_live(mic, max_utts=2, cooldown_s=0)
    assert len(handled) == 2 and mic.cleared == 2 and mic.sink is None


def test_live_loop_prints_led_state_and_logs_wake_checks(monkeypatch, tmp_path, capsys):
    import src.runtime.pipeline as P
    from src.actuators.mock import simulated_listener
    from src.runtime.session_log import SessionLog
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    broker = MockBroker()
    leds = simulated_listener(broker, {"led_pin": 18})
    client = ActuatorClient(broker)
    client.watch_status()
    pipe = Pipeline(None, FakeEncoder(0, 1, 0), LABELS, client, CFG, CFG["audio"])   # activate lights kitchen
    probs = iter([0.1, 0.2, 0.97] * 5)
    monkeypatch.setattr(pipe, "wake_prob", lambda w: next(probs))
    clock = iter(range(0, 1000, 2))
    monkeypatch.setattr(P.time, "time", lambda: next(clock))
    log = SessionLog(root=str(tmp_path), wake_thresh=0.5)
    pipe.run_live(FakeMic(), max_utts=1, cooldown_s=0, log=log)
    log.close([np.zeros(1600, dtype=np.float32)])
    out = capsys.readouterr().out
    assert "WAKE  p(marvin)=0.97" in out
    assert "ACT at exit 1 (after layer 2, layers 3-4 skipped): kitchen_lights on, sent" in out
    assert "LED confirmed by listener:  kitchen=ON  bedroom=off  livingroom=off" in out
    assert "buffer cleared" in out and leds.leds[18].value == 1.0
    timeline = (log.dir / "timeline.txt").read_text()
    assert timeline.count("<<< ABOVE 0.50 -> WAKE") == 1 and "p(marvin)=0.100" in timeline
    rows = (log.dir / "wake_log.csv").read_text().splitlines()
    assert rows[0] == "t_s,buffered_s,p_wake,above_thresh" and rows[-1].endswith("0.970,1")
    events = (log.dir / "events.csv").read_text()
    assert all(k in events for k in ("wake", "command", "led", "buffer_cleared"))
    assert (log.dir / "session.wav").exists()


def test_led_line_says_when_the_listener_is_silent():
    from src.runtime.pipeline import led_line
    assert "no answer" in led_line(None)


def test_led_line_names_the_pins():
    from src.runtime.pipeline import led_line
    st = {"kitchen_lights": "on", "bedroom_lights": "off", "livingroom_lights": "off"}
    pins = {"kitchen_lights": 17, "bedroom_lights": 27, "livingroom_lights": 18}
    assert led_line(st, pins) == ("LED confirmed by listener:  kitchen=ON (GPIO 17, pin 11)  "
                                  "bedroom=off (GPIO 27, pin 13)  livingroom=off (GPIO 18, pin 12)")


def _run_one(monkeypatch, enc):
    import src.runtime.pipeline as P
    from src.actuators.mock import simulated_listener
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    broker = MockBroker()
    cfg = {"led_pin": 18, "room_led_pins": {"kitchen_lights": 17, "bedroom_lights": 27, "livingroom_lights": 18},
           "status_led_pins": {"wake": 22, "reject": 23}}
    act = simulated_listener(broker, cfg)
    client = ActuatorClient(broker)
    client.watch_status()
    pipe = Pipeline(None, enc, LABELS, client, CFG, CFG["audio"])
    monkeypatch.setattr(pipe, "wake_prob", lambda w: 0.97)
    clock = iter(range(0, 1000, 2))
    monkeypatch.setattr(P.time, "time", lambda: next(clock))
    pipe.run_live(FakeMic(), max_utts=1, cooldown_s=0)
    return act, broker


def test_wake_blinks_green_and_accepted_command_does_not_blink_red(monkeypatch):
    act, broker = _run_one(monkeypatch, FakeEncoder(0, 1, 0))           # activate lights kitchen
    assert act.status.leds["wake"].blinks == 1 and act.status.leds["reject"].blinks == 0
    assert act.leds[17].value == 1.0
    topics = [t for t, _ in broker.messages]
    assert topics.index("home/indicator") < topics.index("home/kitchen_lights/set")   # green before the command


def test_unsure_command_blinks_red_and_switches_nothing(monkeypatch):
    act, broker = _run_one(monkeypatch, FakeEncoder(0, 1, 0, p_act=0.0))  # policy rejects
    assert act.status.leds["wake"].blinks == 1 and act.status.leds["reject"].blinks == 1
    assert all(led.value == 0.0 for led in act.leds.values())
    assert not any(t.endswith("/set") for t, _ in broker.messages)


def test_out_of_scope_command_blinks_red(monkeypatch):
    act, _ = _run_one(monkeypatch, FakeEncoder(2, 0, 1))                 # increase heat: no such device
    assert act.status.leds["reject"].blinks == 1
