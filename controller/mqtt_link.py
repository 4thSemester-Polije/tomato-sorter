"""MQTT transport for the ESP32's mirrored serial protocol."""
from __future__ import annotations

import json
import logging
import queue
import threading

from controller.protocol import format_grade, parse_message

logger = logging.getLogger(__name__)


def _reason_code_value(reason_code) -> int:
    return int(getattr(reason_code, "value", reason_code))


def decode_message(topic: str, payload: bytes, topic_prefix: str) -> tuple[str, dict] | None:
    """Decode one ESP32 MQTT status or protocol message."""
    status_topic = f"{topic_prefix}/status"
    telemetry_topic = f"{topic_prefix}/telemetry"
    if topic == status_topic:
        try:
            status = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Payload MQTT status bukan JSON UTF-8 yang valid") from exc
        if not isinstance(status, dict) or not all(
            isinstance(status.get(key), bool) for key in ("wifi_ok", "mqtt_ok")
        ):
            raise ValueError("Status MQTT wajib memiliki wifi_ok dan mqtt_ok bertipe boolean")
        return "status", status
    if topic == telemetry_topic:
        message = parse_message(payload.decode("ascii", errors="replace"))
        return ("message", message) if message is not None else None
    return None


class MqttLink:
    """Paho client that bridges ESP32 MQTT messages to the PC controller."""

    def __init__(self, cfg: dict, client=None, receive_telemetry: bool = True):
        self._cfg = cfg
        self._prefix = cfg["topic_prefix"].strip("/")
        if not self._prefix:
            raise ValueError("mqtt.topic_prefix tidak boleh kosong")
        self._telemetry_topic = f"{self._prefix}/telemetry"
        self._status_topic = f"{self._prefix}/status"
        self._command_topic = f"{self._prefix}/command"
        self._receive_telemetry = receive_telemetry
        self._messages: queue.Queue[dict] = queue.Queue(maxsize=256)
        self._statuses: queue.Queue[dict] = queue.Queue(maxsize=1)
        self._connected = threading.Event()
        if client is None:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=cfg.get("client_id", "tomato-sorter-controller"),
                protocol=mqtt.MQTTv311,
            )
        self._client = client
        self._client.on_connect = self._on_connect
        self._client.on_connect_fail = self._on_connect_fail
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        if cfg.get("tls", False):
            self._client.tls_set()
        username = cfg.get("username") or ""
        if username:
            self._client.username_pw_set(username, cfg.get("password") or None)

    def start(self) -> "MqttLink":
        self._client.connect_async(
            self._cfg["host"],
            int(self._cfg["port"]),
            int(self._cfg.get("keepalive_s", 30)),
        )
        self._client.loop_start()
        return self

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def _on_connect(self, client, _userdata, _flags, reason_code, _properties=None):
        if _reason_code_value(reason_code) != 0:
            print(f"[mqtt] Broker menolak koneksi (reason={reason_code})")
            return
        self._connected.set()
        client.subscribe([(self._telemetry_topic, 1), (self._status_topic, 1)])
        print(f"[mqtt] Terhubung ke {self._cfg['host']}:{self._cfg['port']}")

    def _on_connect_fail(self, _client, _userdata):
        print(f"[mqtt] Gagal terhubung ke {self._cfg['host']}:{self._cfg['port']}; periksa broker dan koneksi jaringan")

    def _on_disconnect(self, _client, _userdata, _disconnect_flags=None, _reason_code=None, _properties=None):
        self._connected.clear()
        if _reason_code is not None and _reason_code_value(_reason_code) != 0:
            print(f"[mqtt] Koneksi broker terputus (reason={_reason_code}); mencoba menyambung ulang")

    def _on_message(self, _client, _userdata, message):
        try:
            decoded = decode_message(message.topic, message.payload, self._prefix)
        except ValueError as exc:
            logger.warning("Mengabaikan payload status MQTT tidak valid: %s", exc)
            return
        if decoded is None:
            return
        kind, payload = decoded
        if kind == "status":
            while True:
                try:
                    self._statuses.get_nowait()
                except queue.Empty:
                    break
            self._statuses.put_nowait(payload)
        elif self._receive_telemetry:
            try:
                self._messages.put_nowait(payload)
            except queue.Full:
                logger.error("Antrean MQTT penuh; pesan telemetry baru dibuang")

    def read_message(self) -> dict | None:
        try:
            return self._messages.get_nowait()
        except queue.Empty:
            return None

    def read_status(self) -> dict | None:
        try:
            return self._statuses.get_nowait()
        except queue.Empty:
            return None

    def send_grade(self, tomato_id: int, grade: str) -> None:
        if not self.connected:
            raise ConnectionError("Broker MQTT belum terhubung; GRADE tidak dikirim")
        info = self._client.publish(
            self._command_topic,
            format_grade(tomato_id, grade).strip(),
            qos=1,
            retain=False,
        )
        if info.rc != 0:
            raise ConnectionError(f"Publikasi MQTT gagal dengan kode {info.rc}")

    def close(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()
