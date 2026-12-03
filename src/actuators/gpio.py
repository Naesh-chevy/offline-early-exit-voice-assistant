"""Drive the pi hardware directly: one LED (or LED strip through a mosfet) per room light.

Only runs on the pi. gpiozero is imported inside so a laptop can still import the repo.
Every room light has its own on/off state (`GpioActuators.state`). Its pin comes from `room_led_pins` in
configs/device.yaml; a room without a pin there uses the shared `led_pin`. Rooms that share a pin drive the same LED,
and that LED follows the last command sent to any of them (the one LED demo setup).
"""
import json

from src.actuators.registry import DEVICES, Command, check


def room_pins(gpio_cfg: dict) -> dict:
    """device -> BCM pin. Rooms not listed in room_led_pins (or set to null) share led_pin."""
    rp = gpio_cfg.get("room_led_pins") or {}
    return {d: rp.get(d) if rp.get(d) is not None else gpio_cfg["led_pin"] for d in DEVICES}


class GpioActuators:
    def __init__(self, gpio_cfg: dict, led_factory=None):
        if led_factory is None:
            from gpiozero import PWMLED
            led_factory = PWMLED
        self.pin_of = room_pins(gpio_cfg)
        self.state = {d: "off" for d in DEVICES}                     # what each room light should be
        self.leds = {pin: led_factory(pin) for pin in sorted(set(self.pin_of.values()))}
        self.light = self.leds.get(gpio_cfg["led_pin"])              # the shared LED (device test, old name)

    def apply(self, cmd: Command) -> None:
        err = check(cmd)
        if err:
            raise ValueError(err)
        self.state[cmd.device] = cmd.action
        self.leds[self.pin_of[cmd.device]].value = 1.0 if cmd.action == "on" else 0.0

    def summary(self) -> str:
        """e.g. 'kitchen=on bedroom=off livingroom=off (pins 18/18/18)'"""
        rooms = " ".join(f"{d.replace('_lights', '')}={v}" for d, v in self.state.items())
        return f"{rooms} (pins {'/'.join(str(self.pin_of[d]) for d in self.state)})"


def handle_message(act, topic: str, payload) -> str:
    """Apply one mqtt message (topic home/<device>/set). Returns what happened, for the log."""
    device = topic.split("/")[1]
    try:
        body = json.loads(payload)
        act.apply(Command(device, body["action"], body.get("value")))
        return f"{device} {body['action']}" + (f"  | {act.summary()}" if hasattr(act, "summary") else "")
    except (ValueError, KeyError, TypeError) as e:   # bad json, missing field or a command the registry refuses
        return f"rejected {topic}: {e}"


def serve_mqtt(gpio_cfg: dict, mqtt_cfg: dict) -> None:
    """Listen on home/+/set and apply commands. Run this on the pi next to the broker."""
    import paho.mqtt.client as mqtt
    act = GpioActuators(gpio_cfg)

    status_topic = f"{mqtt_cfg['topic_prefix']}/status"

    def on_message(client, userdata, msg):
        print(handle_message(act, msg.topic, msg.payload), flush=True)
        # tell the pipeline what the lights are now (retained, so a new subscriber gets the latest state)
        client.publish(status_topic, json.dumps(act.state), qos=1, retain=True)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_message = on_message
    client.connect(mqtt_cfg["host"], mqtt_cfg["port"])
    client.subscribe(f"{mqtt_cfg['topic_prefix']}/+/set")
    client.loop_forever()


if __name__ == "__main__":
    # on the pi: python -m src.actuators.gpio   (mosquitto must be running; test with mosquitto_pub, PI_SETUP §10)
    import argparse

    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--device_cfg", default="configs/device.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.device_cfg))
    a = cfg["actuators"]
    print(f"listening on {a['mqtt']['host']}:{a['mqtt']['port']} {a['mqtt']['topic_prefix']}/+/set, "
          f"room LEDs {room_pins(a['gpio'])}", flush=True)
    serve_mqtt(a["gpio"], a["mqtt"])
