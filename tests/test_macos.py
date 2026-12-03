"""Native macOS paths with no changes to host services or settings."""

import argparse
import ctypes
import errno
import plistlib
import pwd
import socket
import sys
from importlib.resources import files
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from keystone import discovery, doctor, homebrew, launchd, macos_cli, macos_metrics, macos_postgres
from keystone.config import Config, load_config
from keystone.control import ControlService
from keystone.macos_power import prevent_idle_sleep


def test_homebrew_tool_paths(monkeypatch):
    tools = {
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/opt/postgresql@18/bin/psql",
    }
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(homebrew.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(homebrew.shutil, "which", lambda name: str(name) if str(name) in tools else None)
    assert Config().resolve_defaults().ffmpeg_path == "/opt/homebrew/bin/ffmpeg"
    assert homebrew.resolve_tool("psql") == "/usr/local/opt/postgresql@18/bin/psql"
    argv, _ = ControlService._build_psql_command("")
    assert argv[0] == "/usr/local/opt/postgresql@18/bin/psql"
    assert argv[argv.index("-h") + 1] == "/tmp"
    monkeypatch.setenv("KEYSTONE_DEVICE_PSQL_PATH", "/example/psql")
    assert load_config().device.psql_path == "/example/psql"
    assert not load_config(use_env=False).device.psql_path


def test_memory_statistics(monkeypatch):
    class Libc:
        def mach_host_self(self):
            return 42

        def host_statistics64(self, host, flavor, out, count):
            assert host == 42 and flavor == 4
            assert count._obj.value == ctypes.sizeof(macos_metrics._VMStatistics) // 4
            out._obj.active = 30
            out._obj.wired = 20
            out._obj.compressed = 10
            return 0

        mach_port_deallocate = MagicMock()

    libc = Libc()
    monkeypatch.setattr(ctypes, "c_uint32", ctypes.c_uint)  # same ABI on macOS and Linux
    monkeypatch.setattr(macos_metrics, "_host_memory_api", lambda: (libc, 409600, 4096))
    monkeypatch.setattr(ctypes.c_uint32, "in_dll", lambda _lib, _name: 15)
    assert macos_metrics.memory_percent() == 60.0
    libc.mach_port_deallocate.assert_called_once_with(15, 42)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires the Mach host counters")
def test_native_memory_statistics():
    assert 0 < macos_metrics.memory_percent() <= 100


def test_launchd_consumes_and_frees_fds(monkeypatch):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    address = listener.getsockname()
    raw_fds = (ctypes.c_int * 1)(listener.detach())
    lib = MagicMock()

    def check_in(name, descriptors, count):
        assert name == b"aiport-https"
        ctypes.cast(descriptors, ctypes.POINTER(ctypes.POINTER(ctypes.c_int)))[0] = raw_fds
        count._obj.value = 1
        return 0

    lib.launch_activate_socket.side_effect = check_in
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(launchd.ctypes, "CDLL", lambda *_: lib)
    sock, = launchd.activated_sockets(launchd.AIPORT_SOCKET)
    with sock:
        assert sock.getsockname() == address
        assert not sock.get_inheritable()
    lib.free.assert_called_once()

    lib.launch_activate_socket.side_effect = None
    lib.launch_activate_socket.return_value = errno.ESRCH
    assert launchd.activated_sockets(launchd.AIPORT_SOCKET) == []


def test_power_assertion_released(monkeypatch):
    cf = MagicMock()
    cf.CFStringCreateWithCString.side_effect = [1, 2]
    kit = MagicMock()

    def create(_type, _level, _name, result):
        result._obj.value = 34
        return 0

    kit.IOPMAssertionCreateWithName.side_effect = create
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda path: kit if "IOKit" in path else cf)
    monkeypatch.delenv("KEYSTONE_MACOS_PREVENT_SLEEP", raising=False)
    with pytest.raises(RuntimeError), prevent_idle_sleep():
        raise RuntimeError("daemon stopped")
    assert kit.IOPMAssertionRelease.call_args.args[0].value == 34
    assert cf.CFRelease.call_count == 2
    kit.reset_mock()
    monkeypatch.setenv("KEYSTONE_MACOS_PREVENT_SLEEP", "false")
    with prevent_idle_sleep():
        pass
    kit.IOPMAssertionCreateWithName.assert_not_called()


async def test_multicast_prefers_interface_and_falls_back(monkeypatch):
    loop = discovery.asyncio.get_running_loop()
    sock = MagicMock()
    interfaces = []

    def sockopt(_level, opt, data):
        if opt == socket.IP_ADD_MEMBERSHIP:
            interfaces.append(socket.inet_ntoa(data[4:]))
            if interfaces[-1] == "192.0.2.20":
                raise OSError("interface not available")

    sock.setsockopt.side_effect = sockopt

    async def create_endpoint(_, *, sock):
        return MagicMock(), None

    monkeypatch.setattr(discovery.socket, "socket", lambda *_: sock)
    monkeypatch.setattr(loop, "create_datagram_endpoint", create_endpoint)
    service = discovery.DiscoveryService(
        port=10001, advertise_ip="192.0.2.20", info_provider=dict, adopted_provider=bool,
    )
    await service.start()
    await service.stop()
    assert interfaces == ["192.0.2.20", "0.0.0.0"]


def test_sql_bundle_matches_docker():
    root = Path(__file__).resolve().parents[1]
    assert files("keystone").joinpath("data/init-protect-db.sql").read_bytes() == (
        root / "docker/init-protect-db.sql"
    ).read_bytes()


def test_managed_hba_keeps_order_and_is_idempotent():
    source = "# user rules\nlocal all all trust\n"
    hba = macos_postgres.managed_block(source, "local postgres keystone peer map=keystone")
    assert hba.index("peer map=keystone") < hba.index("trust")
    assert macos_postgres.managed_block(hba, "local postgres keystone peer map=keystone") == hba
    assert macos_postgres.managed_block(hba, "local all keystone reject").endswith(source)
    with pytest.raises(ValueError, match="Missing"):
        macos_postgres.managed_block("# BEGIN keystone\n", "ignored")


def test_setup_preserves_config_on_rerun(tmp_path, monkeypatch):
    cluster = macos_postgres.Cluster(tmp_path, "postgresql@18")
    monkeypatch.setattr(macos_cli, "find_cluster", lambda *_: cluster)
    provision = MagicMock()
    monkeypatch.setattr(macos_cli, "provision", provision)
    path = tmp_path / "etc" / "config.yaml"
    args = argparse.Namespace(
        config=path, controller="192.0.2.10", non_interactive=True, ollama="disabled"
    )
    macos_cli._setup(args, tmp_path)
    assert yaml.safe_load(path.read_text())["device"]["postgres_admin_url"] == macos_postgres.PG_ADMIN_URL
    assert path.stat().st_mode & 0o777 == 0o640
    assert (tmp_path / "var/lib/keystone").is_dir()
    original = path.read_text() + "# operator note\n"
    path.write_text(original)
    args.controller = None
    args.ollama = None
    macos_cli._setup(args, tmp_path)
    assert path.read_text() == original
    assert provision.call_count == 2
    assert provision.call_args.args[:2] == (cluster, "192.0.2.10")


def test_launchdaemon_plists_use_nonroot_and_configured_port(tmp_path):
    cluster = macos_postgres.Cluster(tmp_path, "postgresql@18")
    owner = pwd.struct_passwd(("operator", "", 501, 20, "", "/Users/operator", "/bin/zsh"))
    cfg = Config()
    cfg.device.bind_host = "192.0.2.20"
    cfg.aiport.enabled = True
    plists = macos_cli._plists(tmp_path, cluster, cfg, tmp_path / "config.yaml", owner, with_ollama=True)
    assert set(plists) == set(macos_cli.LABELS)
    for plist in plists.values():
        assert plistlib.loads(plistlib.dumps(plist))["UserName"] == "operator"
    assert plists[macos_cli.LABEL]["Sockets"][launchd.AIPORT_SOCKET] == {
        "SockFamily": "IPv4", "SockType": "stream", "SockProtocol": "TCP",
        "SockNodeName": "192.0.2.20", "SockServiceName": "443",
    }
    cfg.aiport.mgmt_port = 8443
    plists = macos_cli._plists(tmp_path, cluster, cfg, tmp_path / "config.yaml", owner, with_ollama=False)
    assert "Sockets" not in plists[macos_cli.LABEL]
    assert len(plists) == 2


def test_doctor_postgres_probes_permissions_without_persisting_changes(monkeypatch):
    cfg = Config()
    cfg.device.postgres_admin_url = macos_postgres.PG_ADMIN_URL
    process = MagicMock(side_effect=["", "3"])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(doctor, "_postgres_tls", lambda host, port: (host, port) == ("127.0.0.1", 5432))
    monkeypatch.setattr(doctor, "_probe_process", process)
    assert doctor._postgres_checks(cfg, "/example/psql") == (True, True, True)
    assert process.call_args_list[0].kwargs["stdin"].endswith("ROLLBACK;\n")
    assert process.call_args_list[1].args[0][-2:] == ["-d", "unifi-protect"]
