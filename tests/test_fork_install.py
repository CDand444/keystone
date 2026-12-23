"""This fork's installer defaults: built-in Ollama, every feature on, offline config."""

import os
import subprocess

import pytest
from test_setup_scripts import CONTROLLER, REPO, _make_fake_venv, _source_install_lib

from keystone.config import load_config


def _generate(tmp_path, monkeypatch, **env):
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    harness = (
        f"{_source_install_lib()}"
        'ask() { die "Unexpected setup prompt"; }\n'
        'ask_secret() { die "Unexpected secret prompt"; }\n'
        'ask_yn() { printf false; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        'keystone_collect_setup "$VENV/bin/python"\n'
        "write_config\n"
    )
    for name in ("KEYSTONE_OLLAMA", "KEYSTONE_OFFLINE", "KEYSTONE_FIREWALL"):
        monkeypatch.delenv(name, raising=False)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "VENV": str(_make_fake_venv(tmp_path)),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
            **env,
        },
        check=True,
    )
    return load_config(config_path)


def test_fork_defaults_write_an_offline_config_for_the_built_in_ollama(tmp_path, monkeypatch):
    config = _generate(tmp_path, monkeypatch)
    assert config.offline is True
    assert config.embeddings.auto_download is False
    assert config.vision.provider == "ollama"
    assert config.vision.base_url == "http://127.0.0.1:11434"
    assert config.vision.model == "qwen3.5:9b"
    assert config.vision.timeout_seconds == 150
    assert config.vision.keep_alive == "8760h"
    for section in (config.stt, config.lpr, config.enhance, config.faces, config.aiport):
        assert section.enabled is True


def test_fork_defaults_respect_explicit_choices(tmp_path, monkeypatch):
    config = _generate(
        tmp_path,
        monkeypatch,
        KEYSTONE_VISION_MODEL="qwen3.5:4b",
        KEYSTONE_FACES_ENABLED="false",
        KEYSTONE_OFFLINE="0",
    )
    assert config.offline is False
    assert config.vision.model == "qwen3.5:4b"
    assert config.faces.enabled is False
    assert config.lpr.enabled is True


@pytest.mark.parametrize("script", ["install.sh", "proxmox-lxc.sh"])
def test_fork_scripts_follow_the_fork(script):
    text = (REPO / "scripts" / script).read_text(encoding="utf-8")
    assert "CDand444/keystone" in text
