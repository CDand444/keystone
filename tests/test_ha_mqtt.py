import asyncio
import json

import pytest

from keystone.config import NotifierConfig
from keystone.ha_mqtt import HomeAssistantBridge, health_snapshot

pytest.importorskip("aiomqtt")

STATUS = {
    "version": "9.9.9",
    "control": {"enabled": True, "connected": False, "lastError": "close_code=1006", "protectVersion": "7.4.118"},
    "search": {"connected": True},
    "aiport": {"enabled": True, "connected": True, "lastError": None},
    "vision": {"provider": "ollama", "ready": True},
    "worker": {"queued": 2, "completed": 10, "failed": 1},
    "cameras": {"cam1": "Front Door"},
}


class FakeClient:
    instances: list["FakeClient"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.published: list[tuple[str, str, bool]] = []
        FakeClient.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def publish(self, topic, payload, qos=0, retain=False):
        self.published.append((topic, payload, retain))


def _bridge(**overrides):
    config = NotifierConfig(mqtt_host="192.0.2.40", mqtt_health_interval_seconds=5, **overrides)
    return HomeAssistantBridge(config, lambda: STATUS, client_factory=FakeClient)


async def _run_once(bridge):
    FakeClient.instances.clear()
    bridge.start()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if FakeClient.instances and any(t.endswith("/health") for t, _, _ in FakeClient.instances[0].published):
            break
    await bridge.stop()
    return FakeClient.instances[0]


def test_health_snapshot_reports_each_protect_link():
    snap = health_snapshot(STATUS)
    assert snap["protect"] == "OFF"
    assert snap["protectLastError"] == "close_code=1006"
    assert snap["search"] == "ON"
    assert snap["aiport"] == "ON"
    assert snap["visionReady"] is True
    assert snap["queued"] == 2


def test_health_snapshot_omits_disabled_devices():
    snap = health_snapshot({"control": {"enabled": False}, "aiport": {"enabled": False}})
    assert "protect" not in snap and "aiport" not in snap


def test_bridge_publishes_availability_discovery_and_health():
    client = asyncio.run(_run_once(_bridge()))
    will = client.kwargs["will"]
    assert (will.topic, will.payload, will.retain) == ("keystone/status", "offline", True)
    topics = {topic: (payload, retain) for topic, payload, retain in client.published}
    assert topics["keystone/status"] == ("online", True)
    link = json.loads(topics["homeassistant/binary_sensor/keystone/protect_link/config"][0])
    assert link["device_class"] == "connectivity"
    assert link["state_topic"] == "keystone/health"
    assert link["availability_topic"] == "keystone/status"
    camera = json.loads(topics["homeassistant/sensor/keystone/last_event_cam1/config"][0])
    assert camera["name"] == "Front Door last event"
    assert camera["state_topic"] == "keystone/events/cam1"
    health, retained = topics["keystone/health"]
    assert retained is True
    assert json.loads(health)["protect"] == "OFF"
    # Every discovery message is retained so Home Assistant rebuilds entities after a restart.
    assert all(retain for topic, _, retain in client.published if topic.startswith("homeassistant/"))


def test_bridge_respects_custom_prefixes():
    client = asyncio.run(_run_once(_bridge(mqtt_topic_prefix="cams/ks/", mqtt_ha_discovery_prefix="ha")))
    topics = [topic for topic, _, _ in client.published]
    assert "cams/ks/status" in topics
    assert "ha/binary_sensor/cams_ks/protect_link/config" in topics


@pytest.mark.parametrize("overrides", [{"mqtt_ha_discovery": False}, {"mqtt_host": ""}])
def test_bridge_disabled(overrides):
    config = NotifierConfig(**{"mqtt_host": "192.0.2.40", **overrides})
    assert not HomeAssistantBridge(config, lambda: STATUS, client_factory=FakeClient).enabled
