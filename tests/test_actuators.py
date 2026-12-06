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
    """Each room switches its own LED (pins from configs/device.yaml), and the status LEDs blink without error."""
    from src.actuators.gpio import GpioActuators
    cfg = yaml.safe_load(open("configs/device.yaml"))["actuators"]["gpio"]
    act = GpioActuators(cfg)
    for room in act.pin_of:
        led = act.leds[act.pin_of[room]]
        act.apply(Command(room, "on"))
        assert led.value == 1.0
        time.sleep(0.3)
        act.apply(Command(room, "off"))
        assert led.value == 0.0
    for event in ("wake", "reject"):
        assert act.indicate(event) == (event in act.status.leds)
        time.sleep(1.0)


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


STATUS_CFG = {"led_pin": 18, "room_led_pins": {"kitchen_lights": 17, "bedroom_lights": 27, "livingroom_lights": 18},
              "status_led_pins": {"wake": 22, "reject": 23}}


def test_status_leds_blink_green_on_wake_and_red_on_reject():
    from src.actuators.gpio import GpioActuators, handle_indicator
    from src.actuators.mock import FakeLED
    act = GpioActuators(STATUS_CFG, led_factory=FakeLED)
    green, red = act.status.leds["wake"], act.status.leds["reject"]
    assert (green.pin, red.pin) == (22, 23)
    assert handle_indicator(act, '{"event": "wake"}') == "wake: green LED blinks"
    assert (green.blinks, red.blinks) == (1, 0)
    assert handle_indicator(act, b'{"event": "reject", "why": "not sure"}') == "reject (not sure): red LED blinks"
    assert (green.blinks, red.blinks) == (1, 1)
    assert "unknown indicator" in handle_indicator(act, '{"event": "party"}')
    assert "bad indicator" in handle_indicator(act, "not json")
    assert (green.blinks, red.blinks) == (1, 1)
    assert all(led.value == 0.0 for led in act.leds.values())     # room LEDs untouched


def test_refused_message_blinks_red_and_keeps_room_leds():
    from src.actuators.gpio import GpioActuators, handle_message
    from src.actuators.mock import FakeLED
    act = GpioActuators(STATUS_CFG, led_factory=FakeLED)
    assert handle_message(act, "home/washroom_lights/set", '{"action": "on"}').startswith("rejected")
    assert act.status.leds["reject"].blinks == 1 and act.status.leds["wake"].blinks == 0
    assert act.state == {d: "off" for d in act.state}


def test_three_room_leds_and_two_status_leds_are_separate():
    from src.actuators.gpio import GpioActuators
    from src.actuators.mock import FakeLED
    act = GpioActuators(STATUS_CFG, led_factory=FakeLED)
    assert sorted(act.leds) == [17, 18, 27] and sorted(act.status.pins.values()) == [22, 23]
    with pytest.raises(ValueError, match="also room LED pins"):
        GpioActuators({**STATUS_CFG, "status_led_pins": {"wake": 17, "reject": 23}}, led_factory=FakeLED)


def test_no_status_pins_means_no_blink_and_no_error():
    from src.actuators.gpio import GpioActuators, handle_indicator
    from src.actuators.mock import FakeLED
    act = GpioActuators({"led_pin": 18, "status_led_pins": {"wake": None}}, led_factory=FakeLED)
    assert act.indicate("wake") is False
    assert handle_indicator(act, '{"event": "reject"}') == "reject: no red LED wired"


def test_client_indicator_message_and_broken_broker():
    broker = MockBroker()
    ActuatorClient(broker).indicate("reject", "not sure")
    assert broker.messages == [("home/indicator", '{"event": "reject", "why": "not sure"}')]

    class Down:
        def publish(self, topic, payload):
            raise OSError("broker down")
    ActuatorClient(Down()).indicate("wake")      # must not raise


def test_wiring_table_comes_from_the_config():
    from src.actuators.gpio import wiring_table
    lines = wiring_table(STATUS_CFG)
    assert "kitchen" in lines[0] and "GPIO 17, pin 11" in lines[0]
    assert "green" in lines[3] and "GPIO 22, pin 15" in lines[3]
    assert "red" in lines[4] and "GPIO 23, pin 16" in lines[4]
    rewired = wiring_table({**STATUS_CFG, "status_led_pins": {"wake": 5, "reject": None}})
    assert "GPIO 5, pin 29" in rewired[3] and "not wired" in rewired[4]


def test_close_switches_every_led_off():
    from src.actuators.gpio import GpioActuators
    from src.actuators.mock import FakeLED
    act = GpioActuators(STATUS_CFG, led_factory=FakeLED)
    act.apply(Command("bedroom_lights", "on"))
    act.close()
    assert all(led.value == 0 for led in list(act.leds.values()) + list(act.status.leds.values()))
