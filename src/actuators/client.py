"""Sends validated commands. Transport is mqtt (or ble, not done yet) from device.yaml."""
import json
import threading

from src.actuators.registry import Command, check


class MqttTransport:
    def __init__(self, host: str, port: int):
        import paho.mqtt.client as mqtt
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.connect(host, port)
        self.client.loop_start()

    def publish(self, topic: str, payload: str) -> None:
        self.client.publish(topic, payload, qos=1).wait_for_publish(timeout=2)

    def subscribe(self, topic: str, callback) -> None:
        self.client.message_callback_add(topic, lambda c, u, m: callback(m.topic, m.payload))
        self.client.subscribe(topic)

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()


class BleTransport:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("ble transport is not written yet, use mqtt")


class ActuatorClient:
    def __init__(self, transport, topic_prefix: str = "home"):
        self.transport = transport
        self.prefix = topic_prefix
        self.status = None                 # last room states the listener reported, e.g. {"kitchen_lights": "on"}
        self._status_event = threading.Event()
        self._expect = None                # (device, action) the next status must show

    def watch_status(self) -> None:
        """Listen for the listener's home/status messages (it sends one after every command it applied)."""
        self.transport.subscribe(f"{self.prefix}/status", self.on_status)

    def on_status(self, topic: str, payload) -> None:
        try:
            self.status = json.loads(payload)
        except (ValueError, TypeError):
            return
        # only a status that shows the last command applied counts as the answer. The broker keeps the last status
        # (retained) and sends it on subscribe, and that old one must not be taken for the reply to a new command.
        if self._expect is None or self.status.get(self._expect[0]) == self._expect[1]:
            self._status_event.set()

    def wait_status(self, timeout: float = 1.0) -> dict | None:
        """Room states after the last send, or None if the listener did not answer in time."""
        return self.status if self._status_event.wait(timeout) else None

    def indicate(self, event: str, why: str = "") -> None:
        """Tell the listener to blink a status LED: 'wake' (green) or 'reject' (red). Never raises: a missing
        listener or broker must not stop the voice loop."""
        try:
            self.transport.publish(f"{self.prefix}/indicator", json.dumps({"event": event, "why": why}))
        except Exception as e:   # noqa: BLE001  (status LEDs are a nice-to-have, the command path is not affected)
            print(f"status LED message not sent: {e}", flush=True)

    def send(self, cmd: Command) -> tuple[bool, str]:
        """Validate then publish. Returns (sent, reason). Bad commands never reach the broker."""
        err = check(cmd)
        if err:
            return False, err
        payload = json.dumps({"action": cmd.action, "value": cmd.value})
        self._status_event.clear()
        self._expect = (cmd.device, cmd.action)
        self.transport.publish(f"{self.prefix}/{cmd.device}/set", payload)
        return True, "ok"


def from_config(cfg: dict) -> ActuatorClient:
    a = cfg["actuators"]
    if a["transport"] == "mqtt":
        t = MqttTransport(a["mqtt"]["host"], a["mqtt"]["port"])
        client = ActuatorClient(t, a["mqtt"]["topic_prefix"])
        client.watch_status()
        return client
    return ActuatorClient(BleTransport(), "home")
