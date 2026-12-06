"""Drive the pi hardware directly: one LED (or LED strip through a mosfet) per room light, plus two status LEDs.

Only runs on the pi. gpiozero is imported inside so a laptop can still import the repo.
Every room light has its own on/off state (`GpioActuators.state`). Its pin comes from `room_led_pins` in
configs/device.yaml; a room without a pin there uses the shared `led_pin`. Rooms that share a pin drive the same LED,
and that LED follows the last command sent to any of them (the one LED demo setup).

Status LEDs (`status_led_pins` in configs/device.yaml, both optional):
  wake   (green) blinks when the wake word is heard,
  reject (red)   blinks when a command is rejected: the exit policy was not sure, the intent is not a device we have,
                 or the listener refused the message.
The pipeline reports wake and reject on <prefix>/indicator; the listener owns the pins and does the blinking.
"""
import json

from src.actuators.registry import DEVICES, Command, check

STATUS_EVENTS = ("wake", "reject")   # the events that have a status LED (green, red)
STATUS_COLOUR = {"wake": "green", "reject": "red"}
# BCM number -> physical header pin, only used to print where to plug a wire
BCM_TO_PHYSICAL = {2: 3, 3: 5, 4: 7, 17: 11, 18: 12, 27: 13, 22: 15, 23: 16, 24: 18, 10: 19, 9: 21, 25: 22, 11: 23,
                   8: 24, 7: 26, 5: 29, 6: 31, 12: 32, 13: 33, 19: 35, 16: 36, 26: 37, 20: 38, 21: 40}


def room_pins(gpio_cfg: dict) -> dict:
    """device -> BCM pin. Rooms not listed in room_led_pins (or set to null) share led_pin."""
    rp = gpio_cfg.get("room_led_pins") or {}
    return {d: rp.get(d) if rp.get(d) is not None else gpio_cfg["led_pin"] for d in DEVICES}


def where(pin: int | None) -> str:
    """'GPIO 17, pin 11' for printing; 'not wired' for None."""
    if pin is None:
        return "not wired"
    return f"GPIO {pin}, pin {BCM_TO_PHYSICAL[pin]}" if pin in BCM_TO_PHYSICAL else f"GPIO {pin}"


def wiring_table(gpio_cfg: dict) -> list[str]:
    """The LED wiring the code will use, read from the gpio section of the device config. This is the single source
    of truth: the listener, the live demo output and scripts/led_test.sh all print from here."""
    lines = [f"  {d.replace('_lights', ''):<11} {where(p):<17} room light on/off" for d, p in room_pins(gpio_cfg).items()]
    status = gpio_cfg.get("status_led_pins") or {}
    for e in STATUS_EVENTS:
        what = "blinks on the wake word" if e == "wake" else "blinks when a command is rejected"
        lines.append(f"  {STATUS_COLOUR[e]:<11} {where(status.get(e)):<17} {what}")
    return lines


class StatusLeds:
    """The green (wake) and red (reject) LEDs. Each blink runs in the background, so the caller never waits.
    A missing or null pin means that LED is not wired and blink() does nothing."""

    def __init__(self, pins: dict | None, led_factory, times: int = 3, on_s: float = 0.15, off_s: float = 0.15):
        self.pins = {e: p for e, p in (pins or {}).items() if e in STATUS_EVENTS and p is not None}
        self.leds = {e: led_factory(p) for e, p in self.pins.items()}
        self.times, self.on_s, self.off_s = times, on_s, off_s

    def blink(self, event: str) -> bool:
        """Blink the LED for this event. False if there is none."""
        led = self.leds.get(event)
        if led is None:
            return False
        led.blink(on_time=self.on_s, off_time=self.off_s, n=self.times, background=True)
        return True


class GpioActuators:
    def __init__(self, gpio_cfg: dict, led_factory=None):
        if led_factory is None:
            from gpiozero import PWMLED
            led_factory = PWMLED
        self.pin_of = room_pins(gpio_cfg)
        status_pins = {e: p for e, p in (gpio_cfg.get("status_led_pins") or {}).items() if p is not None}
        clash = set(status_pins.values()) & set(self.pin_of.values())
        if clash:
            raise ValueError(f"status LED pins {sorted(clash)} are also room LED pins, give them their own GPIO")
        self.state = {d: "off" for d in DEVICES}                     # what each room light should be
        self.leds = {pin: led_factory(pin) for pin in sorted(set(self.pin_of.values()))}
        self.light = self.leds.get(gpio_cfg["led_pin"])              # the shared LED (device test, old name)
        self.status = StatusLeds(status_pins, led_factory)

    def close(self) -> None:
        """All LEDs off and the pins released (called when the listener stops)."""
        for led in list(self.leds.values()) + list(self.status.leds.values()):
            led.value = 0
            if hasattr(led, "close"):
                led.close()

    def indicate(self, event: str) -> bool:
        """Blink the status LED for 'wake' (green) or 'reject' (red)."""
        return self.status.blink(event)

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
        if hasattr(act, "indicate"):
            act.indicate("reject")
        return f"rejected {topic}: {e}"


def handle_indicator(act, payload) -> str:
    """Apply one <prefix>/indicator message, e.g. {"event": "wake"} or {"event": "reject", "why": "..."}."""
    try:
        body = json.loads(payload)
        event = body["event"]
    except (ValueError, KeyError, TypeError) as e:
        return f"bad indicator message: {e}"
    if event not in STATUS_EVENTS:
        return f"unknown indicator event {event!r}"
    blinked = act.indicate(event)
    colour = STATUS_COLOUR[event]
    why = f" ({body['why']})" if body.get("why") else ""
    return f"{event}{why}: " + (f"{colour} LED blinks" if blinked else f"no {colour} LED wired")


def serve_mqtt(gpio_cfg: dict, mqtt_cfg: dict) -> None:
    """Listen on home/+/set and apply commands. Run this on the pi next to the broker."""
    import signal

    import paho.mqtt.client as mqtt
    act = GpioActuators(gpio_cfg)
    # the demo scripts stop the listener with kill (SIGTERM). Turn that into a normal exit so gpiozero switches the
    # LEDs off and releases the pins, instead of leaving the last room LED on.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))

    prefix = mqtt_cfg["topic_prefix"]
    status_topic, indicator_topic = f"{prefix}/status", f"{prefix}/indicator"

    def on_message(client, userdata, msg):
        if msg.topic == indicator_topic:
            print(handle_indicator(act, msg.payload), flush=True)
            return
        print(handle_message(act, msg.topic, msg.payload), flush=True)
        # tell the pipeline what the lights are now (retained, so a new subscriber gets the latest state)
        client.publish(status_topic, json.dumps(act.state), qos=1, retain=True)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_message = on_message
    client.connect(mqtt_cfg["host"], mqtt_cfg["port"])
    client.subscribe(f"{prefix}/+/set")
    client.subscribe(indicator_topic)
    try:
        client.loop_forever()
    finally:
        act.close()


if __name__ == "__main__":
    # on the pi: python -m src.actuators.gpio   (mosquitto must be running; test with mosquitto_pub, PI_SETUP §10)
    import argparse

    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--device_cfg", default="configs/device.yaml", help="the wiring comes from actuators.gpio here")
    ap.add_argument("--pins", action="store_true", help="print the LED wiring from the config and exit")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.device_cfg))
    a = cfg["actuators"]
    if args.pins:
        print(f"LED wiring from {args.device_cfg} (actuators.gpio; ground: any GND pin, e.g. 6, 9, 14, 20):")
        print("\n".join(wiring_table(a["gpio"])))
        raise SystemExit(0)
    print(f"listening on {a['mqtt']['host']}:{a['mqtt']['port']} {a['mqtt']['topic_prefix']}/+/set, "
          f"room LEDs {room_pins(a['gpio'])}, status LEDs {a['gpio'].get('status_led_pins')}", flush=True)
    serve_mqtt(a["gpio"], a["mqtt"])
