import numpy as np
import pytest

from src.encoder.eval_exits import cost, pick, policies, sweep


def fake_outs(n, p_act_early, correct_early, seed=0):
    """Exit 1 has the given ACT prob and is right or wrong for all samples. Exit 3 is always right and confident."""
    ys = np.zeros((n, 4), dtype=int)
    outs = []
    for _ in range(n):
        def o(p, right):
            lab = 0 if right else 1
            return {"action": np.eye(3)[lab] * 9, "obj": np.eye(3)[0] * 9, "location": np.eye(3)[0] * 9,
                    "slot": np.zeros(15), "decision": np.log(np.array([p, (1 - p) / 2, (1 - p) / 2]))}
        outs.append([o(p_act_early, correct_early), o(0.5, True), o(0.99, True)])
    return outs, ys


def test_full_policy_never_stops_early():
    outs, ys = fake_outs(20, 0.99, False)     # exit 1 is confident and wrong
    r = sweep(outs, ys, 5, "valid")
    full = [x for x in r if x["policy"] == "full_reject" and x["act_thresh"] == 0.9][0]
    early = [x for x in r if x["policy"] == "early_reject" and x["act_thresh"] == 0.9][0]
    assert full["mean_exit"] == 3.0 and full["false_action_rate"] == 0.0
    assert early["mean_exit"] == 1.0 and early["false_action_rate"] == 1.0   # it trusted the wrong exit


def test_noreject_never_rejects():
    outs, ys = fake_outs(20, 0.2, True)
    for x in sweep(outs, ys, 5, "valid"):
        if x["policy"] == "early_noreject":
            assert x["reject_rate"] == 0.0


def test_pick_uses_asymmetric_cost():
    rows = [{"policy": "p", "act_thresh": 0.5, "false_action_rate": 0.10, "reject_rate": 0.0},
            {"policy": "p", "act_thresh": 0.9, "false_action_rate": 0.02, "reject_rate": 0.10}]
    assert pick(rows, 1)["p"] == 0.5      # lam 1: 0.10 vs 0.12, acting is cheaper
    assert pick(rows, 10)["p"] == 0.9     # lam 10: 1.0 vs 0.30, rejecting is cheaper
    assert cost(rows[0], 10) == 1.0


def test_compute_cost_moves_pick_to_earlier_exits():
    # the real lambda 10 valid numbers (seed 0): 0.99 is a bit safer, 0.98 stops at layer 3 a lot more often
    rows = [{"policy": "p", "act_thresh": 0.98, "false_action_rate": 0.0253, "reject_rate": 0.0747, "mean_exit": 2.628},
            {"policy": "p", "act_thresh": 0.99, "false_action_rate": 0.0237, "reject_rate": 0.0876, "mean_exit": 2.795}]
    assert pick(rows, 10)["p"] == 0.99                # layers are free: 0.328 vs 0.325
    assert pick(rows, 10, compute=0.1)["p"] == 0.98   # + 0.1 per extra layer: 0.490 vs 0.504
    assert cost(rows[0], 10, 0.1) == pytest.approx(0.253 + 0.0747 + 0.1628)


def test_policy_names():
    assert set(policies(0.9)) == {"early_reject", "early_noreject", "full_reject"}


LABELS = {"action": {"activate": 0, "deactivate": 1, "increase": 2},
          "object": {"heat": 0, "lights": 1, "music": 2},
          "location": {"kitchen": 0, "none": 1, "washroom": 2}}


def one_exit(action, obj, loc, p_act):
    """Same output at every exit, so the policy decides at exit 1 if p_act is high, else rejects at the end."""
    o = {"action": np.eye(3)[action] * 9, "obj": np.eye(3)[obj] * 9, "location": np.eye(3)[loc] * 9,
         "slot": np.zeros(15), "decision": np.log(np.array([p_act, (1 - p_act) / 2, (1 - p_act) / 2]))}
    return [o, o, o]


def row(text, action, obj, loc, speaker="zoya", expected="act"):
    return {"path": f"data/own/{speaker}/x.wav", "text": text, "action": action, "object": obj, "location": loc,
            "speaker": speaker, "expected": expected}


POL = dict(act=[0.9, 0.9, 0.9], rej=[0.95, 0.95, 1.0], allow=True)


def test_per_clip_outcomes():
    from src.encoder.eval_exits import per_clip
    rows = [row("turn on the kitchen lights", "activate", "lights", "kitchen"),           # right
            row("turn on the kitchen lights", "activate", "lights", "kitchen"),           # heard "off"
            row("turn on the lights", "activate", "lights", "none"),                       # rejected
            row("play music", "activate", "music", "none", expected="ignore_no_device"),  # heard right, no device
            row("turn on the washroom lights", "activate", "lights", "washroom", expected="ignore_no_device")]
    outs = [one_exit(0, 1, 0, 0.99), one_exit(1, 1, 0, 0.99), one_exit(0, 1, 1, 0.3),
            one_exit(0, 2, 1, 0.99), one_exit(0, 1, 0, 0.99)]    # last one: washroom heard as kitchen
    c = per_clip(outs, rows, POL, LABELS)
    assert [x["outcome"] for x in c] == ["correct_action", "wrong_action", "missed", "nothing_sent_ok", "wrong_action"]
    assert c[0]["sent"] == "kitchen_lights on" and c[1]["sent"] == "kitchen_lights off"
    assert c[2]["decision"] == "reject" and c[2]["exit"] == 3 and c[0]["exit"] == 1
    assert [x["intent_correct"] for x in c] == [1, 0, 1, 1, 0]


def test_no_room_means_living_room_and_fsc_rows_get_a_speaker():
    from src.encoder.eval_exits import per_clip
    r = row("turn on the lights", "activate", "lights", "none")
    del r["speaker"], r["expected"]            # fsc_test.csv has neither column
    c = per_clip([one_exit(0, 1, 1, 0.99)], [r], POL, LABELS)[0]
    assert c["sent"] == "livingroom_lights on" and c["outcome"] == "correct_action" and c["speaker"] == "fsc"


def test_group_rates_per_speaker_and_phrase():
    from src.encoder.eval_exits import group, per_clip
    rows = [row("lights on", "activate", "lights", "none", "zoya"), row("lights on", "activate", "lights", "none", "zoya"),
            row("lights on", "activate", "lights", "none", "panashe")]
    outs = [one_exit(0, 1, 1, 0.99), one_exit(0, 1, 1, 0.2), one_exit(1, 1, 1, 0.99)]
    clips = per_clip(outs, rows, POL, LABELS)
    spk = {g["speaker"]: g for g in group(clips, "speaker")}
    assert spk["zoya"]["n"] == 2 and spk["zoya"]["reject_rate"] == 0.5 and spk["zoya"]["correct_action_rate"] == 0.5
    assert spk["panashe"]["wrong_action_rate"] == 1.0 and spk["panashe"]["false_action_rate"] == 1.0
    ph = group(clips, "text")
    assert len(ph) == 1 and ph[0]["n"] == 3 and abs(ph[0]["intent_acc"] - 2 / 3) < 1e-9
