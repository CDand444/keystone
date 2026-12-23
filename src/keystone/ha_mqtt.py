"""Home Assistant over MQTT: availability, a health snapshot and discovery for Keystone.

One persistent connection publishes:

* ``<prefix>/status``  ``online`` / ``offline`` (retained; the broker sends ``offline`` as
  Keystone's last will if it dies), so Home Assistant marks every entity unavailable;
* ``<prefix>/health``  a retained JSON snapshot every ``mqtt_health_interval_seconds``:
  whether Protect's control, search and AI Port links are up, the vision model's state and
  the job queue;
* Home Assistant MQTT discovery (retained), so the entities appear on their own: a
  connectivity sensor per Protect link, vision and queue sensors, and a "last event" sensor
  per camera fed by the existing ``<prefix>/events/<camera_id>`` messages.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Callable
from typing import Any

from .brand import APP_NAME, APP_SLUG, APP_VERSION
from .config import NotifierConfig

LOG = logging.getLogger(__name__)

StatusProvider = Callable[[], dict[str, Any]]

_RECONNECT_MAX_S = 60.0


def _object_id(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_") or "unknown"


def health_snapshot(status: dict[str, Any]) -> dict[str, Any]:
    """Reduce Keystone's dashboard status to the fields Home Assistant shows."""
    control = status.get("control") or {}
    search = status.get("search") or {}
    aiport = status.get("aiport") or {}
    vision = status.get("vision") or {}
    worker = status.get("worker") or {}
    snapshot: dict[str, Any] = {
        "version": status.get("version"),
        "protectVersion": control.get("protectVersion"),
        "visionProvider": vision.get("provider"),
        "visionReady": bool(vision.get("ready")),
        "visionLastError": vision.get("lastError"),
        "queued": int(worker.get("queued") or 0),
        "completed": int(worker.get("completed") or 0),
        "failed": int(worker.get("failed") or 0),
        "captionLastSuccessAt": worker.get("captionLastSuccessAt"),
    }
    if control.get("enabled"):
        snapshot["protect"] = "ON" if control.get("connected") else "OFF"
        snapshot["protectLastError"] = control.get("lastError")
        snapshot["search"] = "ON" if search.get("connected") else "OFF"
    if aiport.get("enabled"):
        snapshot["aiport"] = "ON" if aiport.get("connected") else "OFF"
        snapshot["aiportLastError"] = aiport.get("lastError")
    return snapshot


class HomeAssistantBridge:
    """Keeps one MQTT session open for availability, health and discovery."""

    def __init__(
        self,
        config: NotifierConfig,
        status_provider: StatusProvider,
        *,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._status = status_provider
        self._client_factory = client_factory
        self._prefix = config.mqtt_topic_prefix.rstrip("/") or APP_SLUG
        self._discovery_prefix = config.mqtt_ha_discovery_prefix.rstrip("/") or "homeassistant"
        self._task: asyncio.Task[None] | None = None
        self._announced_cameras: set[str] = set()
        self.connected = False
        self.last_error: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.mqtt_host) and self.config.mqtt_ha_discovery

    @property
    def status_topic(self) -> str:
        return f"{self._prefix}/status"

    @property
    def health_topic(self) -> str:
        return f"{self._prefix}/health"

    def start(self) -> None:
        if self.enabled and self._task is None:
            self._task = asyncio.create_task(self._run(), name="keystone-ha-mqtt")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self.connected = False

    def _make_client(self) -> Any:
        import aiomqtt  # type: ignore[import-not-found]

        factory = self._client_factory or aiomqtt.Client
        return factory(
            hostname=self.config.mqtt_host,
            port=self.config.mqtt_port,
            username=self.config.mqtt_username or None,
            password=self.config.mqtt_password or None,
            identifier=f"{APP_SLUG}-ha",
            will=aiomqtt.Will(self.status_topic, "offline", qos=1, retain=True),
        )

    async def _run(self) -> None:
        backoff = 2.0
        while True:
            try:
                async with self._make_client() as client:
                    self.connected = True
                    self.last_error = None
                    backoff = 2.0
                    LOG.info("Home Assistant MQTT bridge connected to %s:%d", self.config.mqtt_host, self.config.mqtt_port)
                    await self._session(client)
            except asyncio.CancelledError:
                raise
            except ImportError:
                LOG.warning("MQTT configured but aiomqtt is not installed (`pip install -e \".[mqtt]\"`)")
                return
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.warning("Home Assistant MQTT bridge disconnected (%s); retrying in %.0fs", self.last_error, backoff)
            self.connected = False
            self._announced_cameras.clear()
            await asyncio.sleep(backoff)
            backoff = min(_RECONNECT_MAX_S, backoff * 2)

    async def _session(self, client: Any) -> None:
        await client.publish(self.status_topic, "online", qos=1, retain=True)
        await self._publish_device_discovery(client)
        while True:
            try:
                status = self._status()
            except Exception:  # a status bug must not drop the broker session
                LOG.exception("Could not build Keystone status for Home Assistant")
                status = {}
            for camera_id, name in (status.get("cameras") or {}).items():
                await self._publish_camera_discovery(client, str(camera_id), str(name or camera_id))
            await client.publish(self.health_topic, json.dumps(health_snapshot(status)), qos=0, retain=True)
            await asyncio.sleep(max(5.0, float(self.config.mqtt_health_interval_seconds)))

    def _device(self) -> dict[str, Any]:
        return {
            "identifiers": [f"{APP_SLUG}_{_object_id(self._prefix)}"],
            "name": APP_NAME,
            "manufacturer": "Keystone (open source)",
            "model": "Virtual AI Key / AI Port",
            "sw_version": APP_VERSION,
        }

    def _entity(self, unique: str, name: str, **fields: Any) -> dict[str, Any]:
        return {
            "name": name,
            "unique_id": f"{APP_SLUG}_{_object_id(self._prefix)}_{unique}",
            "availability_topic": self.status_topic,
            "device": self._device(),
            **fields,
        }

    async def _publish_config(self, client: Any, component: str, object_id: str, payload: dict[str, Any]) -> None:
        topic = f"{self._discovery_prefix}/{component}/{_object_id(self._prefix)}/{object_id}/config"
        await client.publish(topic, json.dumps(payload), qos=1, retain=True)

    async def _publish_device_discovery(self, client: Any) -> None:
        health = self.health_topic
        for key, label in (("protect", "Protect link"), ("search", "Find Anything link"), ("aiport", "AI Port link")):
            await self._publish_config(
                client,
                "binary_sensor",
                f"{key}_link",
                self._entity(
                    f"{key}_link",
                    label,
                    device_class="connectivity",
                    entity_category="diagnostic",
                    state_topic=health,
                    value_template=f"{{{{ value_json.{key} | default('OFF') }}}}",
                    json_attributes_topic=health,
                    json_attributes_template=(
                        f"{{{{ {{'last_error': value_json.{key}LastError | default(none)}} | tojson }}}}"
                    ),
                ),
            )
        await self._publish_config(
            client,
            "binary_sensor",
            "vision_ready",
            self._entity(
                "vision_ready",
                "Vision model ready",
                device_class="running",
                entity_category="diagnostic",
                state_topic=health,
                value_template="{{ 'ON' if value_json.visionReady else 'OFF' }}",
            ),
        )
        for key, label, unit in (("queued", "Queued jobs", "jobs"), ("failed", "Failed jobs", "jobs")):
            await self._publish_config(
                client,
                "sensor",
                key,
                self._entity(
                    key,
                    label,
                    entity_category="diagnostic",
                    state_class="measurement" if key == "queued" else "total_increasing",
                    unit_of_measurement=unit,
                    state_topic=health,
                    value_template=f"{{{{ value_json.{key} }}}}",
                ),
            )

    async def _publish_camera_discovery(self, client: Any, camera_id: str, camera_name: str) -> None:
        if camera_id in self._announced_cameras:
            return
        events = f"{self._prefix}/events/{camera_id}"
        await self._publish_config(
            client,
            "sensor",
            f"last_event_{_object_id(camera_id)}",
            self._entity(
                f"last_event_{_object_id(camera_id)}",
                f"{camera_name} last event",
                icon="mdi:cctv",
                state_topic=events,
                # HA caps sensor states at 255 characters; the full text stays in the attributes.
                value_template="{{ value_json.description | truncate(250, true) }}",
                json_attributes_topic=events,
                json_attributes_template=(
                    "{{ {'description': value_json.description, 'people': value_json.people,"
                    " 'tags': value_json.tags, 'event_id': value_json.eventId,"
                    " 'event_time_ms': value_json.eventTimestampMs} | tojson }}"
                ),
            ),
        )
        self._announced_cameras.add(camera_id)
