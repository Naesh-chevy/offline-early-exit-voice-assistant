import json
import time

import pytest
import yaml

from src.actuators.client import ActuatorClient
from src.actuators.mock import MockBroker
from src.actuators.registry import Command, check, intent_to_command


def test_valid_commands_pass():
    for room in ["kitchen", "bedroom", "livingroom"]:
        assert check(Command(f"{room}_lights", "on")) is None
        assert check(Command(f"{room}_lights", "off")) is None


def test_bad_commands_rejected():
    assert "unknown device" in check(Command("garage_door", "open"))
    assert "unknown device" in check(Command("washroom_lights", "on"))
    assert "unknown device" in check(Command("bedroom_curtains", "open"))   # out of scope for now
    assert "cannot" in check(Command("kitchen_lights", "brightness", 40))
    assert "no value" in check(Command("kitchen_lights", "on", 5))


def test_mock_receives_exact_payload():
    broker = MockBroker()
    client = ActuatorClient(broker, "home")
    sent, why = client.send(Command("livingroom_lights", "off"))
    assert sent and why == "ok"
    topic, payload = broker.messages[0]
    assert topic == "home/livingroom_lights/set"
    assert json.loads(payload) == {"action": "off", "value": None}
    assert payload == '{"action": "off", "value": null}'


def test_invalid_command_never_reaches_broker():
    broker = MockBroker()
    sent, why = ActuatorClient(broker).send(Command("washroom_lights", "on"))
    assert not sent and "unknown device" in why
    assert broker.messages == []


def test_subscriber_gets_message():
    broker = MockBroker()
    got = []
    broker.subscribe("home/", lambda t, p: got.append((t, p)))
    ActuatorClient(broker).send(Command("bedroom_lights", "on"))
    assert got == [("home/bedroom_lights/set", '{"action": "on", "value": null}')]


def test_intent_mapping():
    c = intent_to_command("activate", "lights", "kitchen")
    assert (c.device, c.action) == ("kitchen_lights", "on")
    c = intent_to_command("deactivate", "lights", "bedroom")
    assert (c.device, c.action) == ("bedroom_lights", "off")


def test_no_room_means_living_room():
    c = intent_to_command("activate", "lights", "none")      # "turn on the lights"
    assert (c.device, c.action) == ("livingroom_lights", "on")


def test_out_of_scope_intents_give_no_command():
    assert intent_to_command("activate", "lights", "washroom") is None   # no such device
    assert intent_to_command("activate", "music", "none") is None
    assert intent_to_command("bring", "newspaper", "none") is None
    assert intent_to_command("increase", "heat", "none", 22) is None     # thermostat is out of scope
    assert intent_to_command("activate", "curtains", "bedroom") is None  # so are curtains


@pytest.mark.device
def test_light_toggles():
    from src.actuators.gpio import GpioActuators
    cfg = yaml.safe_load(open("configs/device.yaml"))["actuators"]["gpio"]
    act = GpioActuators(cfg)
    act.apply(Command("kitchen_lights", "on"))
    assert act.light.value == 1.0
    time.sleep(0.5)
    act.apply(Command("kitchen_lights", "off"))
    assert act.light.value == 0.0


class FakeLed:
    def __init__(self, pin):
        self.pin, self.value = pin, 0.0


def test_listener_switches_led_and_rejects_bad_messages():
    from src.actuators.gpio import GpioActuators, handle_message
    act = GpioActuators({"led_pin": 18}, led_factory=FakeLed)
    assert handle_message(act, "home/kitchen_lights/set", '{"action": "on", "value": null}').startswith("kitchen_lights on")
    assert act.light.value == 1.0 and act.state["kitchen_lights"] == "on"
    assert handle_message(act, "home/kitchen_lights/set", b'{"action": "off", "value": null}').startswith("kitchen_lights off")
    assert act.light.value == 0.0
    assert handle_message(act, "home/washroom_lights/set", '{"action": "on"}').startswith("rejected")
    assert handle_message(act, "home/kitchen_lights/set", "not json").startswith("rejected")
    assert act.light.value == 0.0


def test_each_room_keeps_its_own_state_and_pin():
    from src.actuators.gpio import GpioActuators
    cfg = {"led_pin": 18, "room_led_pins": {"kitchen_lights": 17, "bedroom_lights": 27, "livingroom_lights": None}}
    act = GpioActuators(cfg, led_factory=FakeLed)
    assert act.pin_of == {"kitchen_lights": 17, "bedroom_lights": 27, "livingroom_lights": 18}
    act.apply(Command("kitchen_lights", "on"))
    act.apply(Command("bedroom_lights", "on"))
    act.apply(Command("bedroom_lights", "off"))
    assert act.state == {"kitchen_lights": "on", "bedroom_lights": "off", "livingroom_lights": "off"}
    assert (act.leds[17].value, act.leds[27].value, act.leds[18].value) == (1.0, 0.0, 0.0)
    assert act.summary() == "kitchen=on bedroom=off livingroom=off (pins 17/27/18)"


def test_one_shared_led_follows_the_last_command_but_rooms_keep_state():
    from src.actuators.gpio import GpioActuators
    act = GpioActuators({"led_pin": 18}, led_factory=FakeLed)
    assert list(act.leds) == [18]
    act.apply(Command("kitchen_lights", "on"))
    act.apply(Command("livingroom_lights", "off"))
    assert act.leds[18].value == 0.0
    assert act.state["kitchen_lights"] == "on" and act.state["livingroom_lights"] == "off"


def test_stale_status_is_not_taken_as_the_reply():
    from src.actuators.client import ActuatorClient
    from src.actuators.mock import MockBroker
    broker = MockBroker()
    client = ActuatorClient(broker)
    client.watch_status()
    client.send(Command("kitchen_lights", "on"))           # nobody listening yet
    broker.publish("home/status", '{"kitchen_lights": "off", "bedroom_lights": "off", "livingroom_lights": "off"}')
    assert client.wait_status(0.05) is None               # old retained state, not the answer
    broker.publish("home/status", '{"kitchen_lights": "on", "bedroom_lights": "off", "livingroom_lights": "off"}')
    assert client.wait_status(0.05)["kitchen_lights"] == "on"
