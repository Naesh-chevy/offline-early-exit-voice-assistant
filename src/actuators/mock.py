"""In memory broker for tests. Same publish() as the real mqtt transport."""


class MockBroker:
    def __init__(self):
        self.messages = []   # (topic, payload str)
        self.subs = []       # (prefix, callback)

    def publish(self, topic: str, payload: str) -> None:
        self.messages.append((topic, payload))
        for prefix, cb in self.subs:
            if topic.startswith(prefix):
                cb(topic, payload)

    def subscribe(self, prefix: str, callback) -> None:
        self.subs.append((prefix, callback))


class FakeLED:
    """Stands in for gpiozero.PWMLED (no gpio on a laptop)."""

    def __init__(self, pin):
        self.pin, self.value, self.blinks = pin, 0.0, 0

    def blink(self, on_time=1.0, off_time=1.0, n=None, background=True, **kw):
        self.blinks += 1


def simulated_listener(broker: MockBroker, gpio_cfg: dict, prefix: str = "home"):
    """Same as the pi listener (gpio.serve_mqtt) but in memory with fake LEDs: applies home/<device>/set,
    publishes the room states on home/status and blinks the status LEDs on home/indicator. Returns the GpioActuators so a test can look at the LEDs."""
    import json

    from src.actuators.gpio import GpioActuators, handle_indicator, handle_message
    act = GpioActuators(gpio_cfg, led_factory=FakeLED)

    def on_set(topic, payload):
        if topic == f"{prefix}/indicator":
            print("[simulated listener]", handle_indicator(act, payload), flush=True)
        elif topic.endswith("/set"):
            print("[simulated listener]", handle_message(act, topic, payload), flush=True)
            broker.publish(f"{prefix}/status", json.dumps(act.state))
    broker.subscribe(f"{prefix}/", on_set)
    return act
