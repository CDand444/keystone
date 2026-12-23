import pytest

from keystone.config import load_config


def _config(tmp_path, body: str):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"state_dir: {tmp_path.as_posix()}/state\ncontroller:\n  host: 192.168.1.1\n{body}",
        encoding="utf-8",
    )
    return path


def test_offline_disables_every_runtime_download(tmp_path):
    cfg = load_config(_config(tmp_path, "offline: true\nvision:\n  base_url: http://127.0.0.1:11434\n"))
    assert cfg.offline is True
    for flag in (
        cfg.embeddings.auto_download,
        cfg.faces.auto_download,
        cfg.enhance.auto_download,
        cfg.stt.auto_download,
        cfg.lpr.auto_download,
        cfg.aiport.detector_auto_download,
        cfg.aiport.audio_vad_auto_download,
        cfg.aiport.audio_alarms_auto_download,
        cfg.aiport.package_auto_download,
        cfg.vision.auto_download,
    ):
        assert flag is False


def test_online_keeps_downloads(tmp_path):
    cfg = load_config(_config(tmp_path, ""))
    assert cfg.offline is False
    assert cfg.embeddings.auto_download is True


@pytest.mark.parametrize(
    "body",
    [
        "vision:\n  provider: openai\n",
        "vision:\n  provider: anthropic\n",
        "vision:\n  provider: gemini\n  api_key: x\n",
        "vision:\n  base_url: http://8.8.8.8:11434\n",
        "vision:\n  provider: disabled\nnotifier:\n  webhook_url: https://1.1.1.1/hook\n",
        "vision:\n  provider: disabled\nnotifier:\n  mqtt_host: 9.9.9.9\n",
    ],
)
def test_offline_rejects_internet_endpoints(tmp_path, body):
    with pytest.raises(ValueError, match="offline"):
        load_config(_config(tmp_path, "offline: true\n" + body))


def test_offline_accepts_lan_endpoints(tmp_path):
    cfg = load_config(
        _config(
            tmp_path,
            "offline: true\nvision:\n  base_url: http://10.0.0.5:11434\n"
            "notifier:\n  webhook_url: http://192.168.1.20/hook\n  mqtt_host: 172.16.0.2\n",
        )
    )
    assert cfg.vision.base_url == "http://10.0.0.5:11434"


def test_offline_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_OFFLINE", "true")
    cfg = load_config(_config(tmp_path, "vision:\n  provider: disabled\n"))
    assert cfg.offline is True
    assert cfg.lpr.auto_download is False
