"""Edge cases for the pipeline with the mock actuator: silence, empty audio, rejects, devices we do not have.

Uses the real FSC label map (as in the v0.1 release) so every intent the model can say is covered.
"""
import json

import numpy as np
import pytest
import yaml

from src.actuators.client import ActuatorClient
from src.actuators.mock import MockBroker
from src.encoder.exits import ACT, CONTINUE, REJECT
from src.runtime.pipeline import Pipeline

CFG = yaml.safe_load(open("configs/train_encoder.yaml"))
LABELS = {
    "action": {"activate": 0, "bring": 1, "change language": 2, "deactivate": 3, "decrease": 4, "increase": 5},
    "location": {"bedroom": 0, "kitchen": 1, "none": 2, "washroom": 3},
    "object": {"Chinese": 0, "English": 1, "German": 2, "Korean": 3, "heat": 4, "juice": 5, "lamp": 6, "lights": 7,
               "music": 8, "newspaper": 9, "none": 10, "shoes": 11, "socks": 12, "volume": 13},
}


def logits(decision):
    """Decision logits that put almost all the probability on one outcome (ACT, CONTINUE or REJECT)."""
    p = np.full(3, 0.001)
    p[decision] = 0.998
    return np.log(p)


class ScriptedEncoder:
    """Stands in for SegmentedEncoder. decisions[k] is what exit k says. Records the mel and which exits ran."""

    def __init__(self, action, obj, loc, decisions):
        self.intent = (LABELS["action"][action], LABELS["object"][obj], LABELS["location"][loc])
        self.decisions = decisions
        self.ran, self.mel = [], None

    def start(self, mel):
        self.mel = mel
        self.ran = []

    def exit_fn(self, k):
        self.ran.append(k)
        a, o, l = self.intent
        return {"action": np.eye(6)[a] * 9, "obj": np.eye(14)[o] * 9, "location": np.eye(4)[l] * 9,
                "slot": np.zeros(15), "decision": logits(self.decisions[k])}


def make(enc):
    broker = MockBroker()
    return Pipeline(None, enc, LABELS, ActuatorClient(broker), CFG, CFG["audio"]), broker


def acts_now(action="activate", obj="lights", loc="kitchen"):
    return ScriptedEncoder(action, obj, loc, [ACT, ACT, ACT])


@pytest.mark.parametrize("wave", [np.zeros(1, dtype=np.float32),       # what run_live passes when nothing was heard
                                  np.zeros(0, dtype=np.float32),       # empty audio
                                  np.zeros(64000, dtype=np.float32),   # 4 s of digital silence
                                  np.random.default_rng(0).normal(0, 1e-4, 64000).astype(np.float32)])  # mic hiss
def test_silence_and_empty_audio_give_a_normal_4s_mel(wave):
    enc = ScriptedEncoder("activate", "lights", "kitchen", [CONTINUE, CONTINUE, REJECT])
    pipe, broker = make(enc)
    info = pipe.handle_utterance(wave)
    assert enc.mel.shape == (CFG["audio"]["n_mels"], 400) and np.isfinite(enc.mel).all()
    assert info["decision"] == "reject" and not info["sent"] and broker.messages == []


def test_silence_after_wake_word_in_the_live_loop_sends_nothing(monkeypatch):
    """The wake word fires, then nobody speaks: the mic sink stays empty and the loop must not crash or act."""
    import src.runtime.pipeline as P

    class Ring:
        def read_last(self, n):
            return np.zeros(n, dtype=np.float32)

        def clear(self):
            pass

    class SilentMic:
        speech, sink, ring = False, None, Ring()

    clock = iter(range(0, 10000, 2))          # every time() call moves 2 s on, so listening ends right away
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    monkeypatch.setattr(P.time, "time", lambda: next(clock))
    enc = ScriptedEncoder("activate", "lights", "kitchen", [CONTINUE, CONTINUE, REJECT])
    pipe, broker = make(enc)
    monkeypatch.setattr(pipe, "wake_prob", lambda w: 0.99)
    seen = []
    real = pipe.handle_utterance
    monkeypatch.setattr(pipe, "handle_utterance", lambda w: seen.append(len(w)) or real(w))
    mic = SilentMic()
    pipe.run_live(mic, max_utts=1)
    assert seen == [1] and enc.ran == [0, 1, 2] and mic.sink is None
    assert not any(t.endswith("/set") for t, _ in broker.messages)               # no command was sent
    # only the status LED events: green on the wake word, then red for the reject
    assert [json.loads(m)["event"] for t, m in broker.messages if t == "home/indicator"] == ["wake", "reject"]


def test_reject_at_the_first_exit_never_runs_the_later_segments():
    enc = ScriptedEncoder("activate", "lights", "kitchen", [REJECT, ACT, ACT])
    pipe, broker = make(enc)
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert info["decision"] == "reject" and info["exit"] == 1 and enc.ran == [0]
    assert "repeat" in info["why"] and broker.messages == []


def test_unsure_until_the_end_is_rejected_at_the_last_exit():
    enc = ScriptedEncoder("activate", "lights", "kitchen", [CONTINUE, CONTINUE, CONTINUE])
    pipe, broker = make(enc)
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    # the last exit can not continue (nothing left to run), so an unsure last exit means reject
    assert info["decision"] == "reject" and info["exit"] == 3 and enc.ran == [0, 1, 2]
    assert not info["sent"] and broker.messages == []


def test_continue_then_act_sends_from_the_exit_that_was_sure():
    enc = ScriptedEncoder("deactivate", "lights", "bedroom", [CONTINUE, ACT, ACT])
    pipe, broker = make(enc)
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert info["exit"] == 2 and enc.ran == [0, 1]
    assert broker.messages == [("home/bedroom_lights/set", '{"action": "off", "value": null}')]


@pytest.mark.parametrize("action,obj,loc", [
    ("activate", "lights", "washroom"),     # an FSC room with no light in our registry
    ("increase", "heat", "none"),           # thermostat, out of scope
    ("activate", "music", "none"),
    ("increase", "volume", "none"),
    ("bring", "shoes", "none"),
    ("increase", "lights", "kitchen"),      # a real light, but it can only go on and off
    ("change language", "Chinese", "none"),
    ("activate", "lamp", "bedroom"),        # FSC has "lamp", our registry only knows "lights"
])
def test_confident_command_for_a_device_we_do_not_have_sends_nothing(action, obj, loc):
    pipe, broker = make(acts_now(action, obj, loc))
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert info["decision"] == "act" and not info["sent"] and info["command"] is None
    assert "not a device we have" in info["why"] and broker.messages == []


@pytest.mark.parametrize("action,loc,topic,state", [
    ("activate", "kitchen", "home/kitchen_lights/set", "on"),
    ("deactivate", "kitchen", "home/kitchen_lights/set", "off"),
    ("activate", "bedroom", "home/bedroom_lights/set", "on"),
    ("deactivate", "bedroom", "home/bedroom_lights/set", "off"),
    ("activate", "none", "home/livingroom_lights/set", "on"),     # no room said = living room
    ("deactivate", "none", "home/livingroom_lights/set", "off"),
])
def test_every_supported_command_sends_exactly_one_message(action, loc, topic, state):
    pipe, broker = make(acts_now(action, "lights", loc))
    info = pipe.handle_utterance(np.zeros(64000, dtype=np.float32))
    assert info["sent"] and broker.messages == [(topic, f'{{"action": "{state}", "value": null}}')]


def test_loud_clipped_audio_still_gives_finite_features():
    enc = acts_now()
    pipe, broker = make(enc)
    wave = np.clip(np.random.default_rng(1).normal(0, 5, 64000), -1, 1).astype(np.float32)
    pipe.handle_utterance(wave)
    assert np.isfinite(enc.mel).all() and len(broker.messages) == 1


def test_longer_than_4s_is_cropped_not_rejected():
    enc = acts_now()
    pipe, broker = make(enc)
    pipe.handle_utterance(np.zeros(16000 * 9, dtype=np.float32))
    assert enc.mel.shape[1] == 400 and len(broker.messages) == 1
