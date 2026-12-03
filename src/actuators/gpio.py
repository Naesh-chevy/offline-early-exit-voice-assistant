"""Drive the pi hardware directly: the LED strip (pwm output through the mosfet).

Only runs on the pi. gpiozero is imported inside so a laptop can still import the repo.
Scope is lights on and off. With one LED strip wired, every room's light command drives the same LED (demo setup).
"""
import json

from src.actuators.registry import Command, check


class GpioActuators:
    def __init__(self, gpio_cfg: dict):
        from gpiozero import PWMLED
        self.light = PWMLED(gpio_cfg["led_pin"])

    def apply(self, cmd: Command) -> None:
        err = check(cmd)
        if err:
            raise ValueError(err)
        if cmd.action == "on":
            self.light.value = 1.0
        elif cmd.action == "off":
            self.light.value = 0.0


def handle_message(act, topic: str, payload) -> str:
    """Apply one mqtt message (topic home/<device>/set). Returns what happened, for the log."""
    device = topic.split("/")[1]
    try:
        body = json.loads(payload)
        act.apply(Command(device, body["action"], body.get("value")))
        return f"{device} {body['action']}"
    except (ValueError, KeyError, TypeError) as e:   # bad json, missing field or a command the registry refuses
        return f"rejected {topic}: {e}"


def serve_mqtt(gpio_cfg: dict, mqtt_cfg: dict) -> None:
    """Listen on home/+/set and apply commands. Run this on the pi next to the broker."""
    import paho.mqtt.client as mqtt
    act = GpioActuators(gpio_cfg)

    def on_message(client, userdata, msg):
        print(handle_message(act, msg.topic, msg.payload), flush=True)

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
          f"LED on GPIO {a['gpio']['led_pin']}", flush=True)
    serve_mqtt(a["gpio"], a["mqtt"])
