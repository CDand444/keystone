#!/usr/bin/env bash
# Install or update Keystone on Debian 13+ or Ubuntu 24.04+, such as a Proxmox LXC
# container or a VM. Run it as root on that machine:
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/install.sh)"
#
# It installs PostgreSQL with pgvector for Find Anything, Keystone in /opt/keystone,
# its settings in /etc/keystone/config.yaml, and a `keystone` systemd service. Run it
# again to update: it keeps your config, database and state.
#
# Optional environment variables:
#   KEYSTONE_CONTROLLER_IP    UniFi Protect's IPv4 address (asked for on first install)
#   KEYSTONE_VISION_BASE_URL  Ollama or OpenAI-compatible URL (empty disables event descriptions)
#   KEYSTONE_OLLAMA_URL       Fallback for KEYSTONE_VISION_BASE_URL when unset
#   KEYSTONE_REF              Git tag or branch to install (default: main of this fork)
#   KEYSTONE_SRC              Install from this local checkout instead of GitHub
#   KEYSTONE_OLLAMA           1 (default) installs Ollama on this machine for event descriptions
#   KEYSTONE_VISION_MODEL     Ollama vision model to pull (default: qwen3.5:9b)
#   KEYSTONE_NVIDIA_DRIVER    Host NVIDIA driver version; installs its matching user-space libraries
#   KEYSTONE_FIREWALL         1 (default) locks this machine to the LAN with nftables when done
#
# Offline use: this script needs internet. When it finishes, every model is on disk, config.yaml
# has `offline: true` (no downloads, LAN-only endpoints) and the firewall blocks the internet.
# Run it again to update: it lifts the firewall while it works and restores it at the end.
set -euo pipefail

REPO_URL=${KEYSTONE_REPO_URL:-https://github.com/CDand444/keystone.git}
OLLAMA_VERSION=v0.40.19
OLLAMA_SHA256=8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f
VISION_MODEL=${KEYSTONE_VISION_MODEL:-qwen3.5:9b}
APP_DIR=/opt/keystone
SRC_DIR=$APP_DIR/src
VENV=$APP_DIR/venv
CONFIG=/etc/keystone/config.yaml
UNIT=/etc/systemd/system/keystone.service
# Keystone runs as the `keystone` user and connects over the local socket as the
# `keystone` role to set the password Protect rotates for its search database
# (device.sync_postgres_password). PostgreSQL only lets a role with CREATEROLE and
# ADMIN on `unifi-protect` do that, so the role is not a superuser but can take over
# `unifi-protect`.
ADMIN_URL="postgresql:///postgres?host=/var/run/postgresql"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

ask() {  # ask PROMPT: prints the answer, read from the terminal
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -p "$1" answer </dev/tty
  printf '%s' "$answer"
}

# write_if_changed DEST MODE OWNER: replace DEST with stdin; succeeds only if it changed.
write_if_changed() {
  local tmp
  tmp=$(mktemp)
  cat >"$tmp"
  if [ -f "$1" ] && cmp -s "$tmp" "$1"; then
    rm -f "$tmp"
    return 1
  fi
  install -m "$2" -o "${3%:*}" -g "${3#*:}" "$tmp" "$1"
  rm -f "$tmp"
}

write_config() {
  local controller vision_url contents
  controller=${KEYSTONE_CONTROLLER_IP:-$(ask "UniFi Protect controller IPv4 address: ")}
  "$VENV/bin/python" -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$controller" 2>/dev/null ||
    die "Enter a single IPv4 address for the Protect controller (got '$controller')."
  if [ "${KEYSTONE_OLLAMA:-1}" = 1 ]; then
    vision_url=http://127.0.0.1:11434
  else
    vision_url=${KEYSTONE_VISION_BASE_URL-${KEYSTONE_OLLAMA_URL-$(ask "Ollama or OpenAI-compatible URL for event descriptions, e.g. http://192.0.2.20:11434 (Enter to disable descriptions for now): ")}}
  fi
  case "$vision_url" in "" | http://* | https://*) ;; *) die "The vision server URL must start with http:// or https://." ;; esac

  contents=$("$VENV/bin/python" - "$SRC_DIR/config.example.yaml" "$controller" "$vision_url" "$VISION_MODEL" <<'PY'
import re
import sys
from pathlib import Path

import yaml

template, controller, vision_url, vision_model = sys.argv[1:]
contents = Path(template).read_text(encoding="utf-8")
vision_field, vision_value = "provider", "disabled"
if vision_url:
    vision_field = "base_url"
    vision_value = yaml.safe_dump(vision_url, default_style='"', width=float("inf")).strip()
edits = [
    ("controller", "host", f'"{controller}"'),
    ("vision", vision_field, vision_value),
    # This fork's defaults: third-party cameras, faces, plates and transcripts on.
    ("aiport", "enabled", "true"),
    ("faces", "enabled", "true"),
    ("lpr", "enabled", "true"),
    ("stt", "enabled", "true"),
]
if vision_url:
    edits.append(("vision", "model", yaml.safe_dump(vision_model, default_style='"').strip()))
    # A cold model load can outlast the 75 s default on the first event after a restart.
    edits.append(("vision", "timeout_seconds", "150"))
if vision_url == "http://127.0.0.1:11434":
    # The built-in Ollama serves only Keystone: keep its model resident on the GPU.
    edits.append(("vision", "keep_alive", "8760h"))
for section, field, value in edits:
    contents, count = re.subn(
        rf"(?m)^({section}:\n(?:  .*\n)*?  {field}:) .+$",
        lambda match: f"{match[1]} {value}",
        contents,
    )
    if count != 1:
        sys.exit(f"Could not set {section}.{field} from {template}.")
contents, count = re.subn(
    r"(?m)^log_level: .+$",
    lambda m: m[0] + "\noffline: true                     # No runtime downloads; LAN/loopback endpoints only",
    contents,
)
if count != 1:
    sys.exit(f"Could not set offline from {template}.")
print(contents, end="")
PY
  )
  mkdir -p "$(dirname "$CONFIG")"
  printf '%s\n' "$contents" | write_if_changed "$CONFIG" 0640 root:keystone
}

pg() { (cd / && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -qtA "$@"); }

[ "$(id -u)" -eq 0 ] || die "Run this as root."
# shellcheck source=/dev/null
. /etc/os-release
case "${ID:-}:${VERSION_ID:-}" in
  debian:1[3-9]* | debian:[2-9][0-9]* | ubuntu:2[4-9].* | ubuntu:[3-9][0-9].*) ;;
  *) die "Keystone needs Debian 13+ or Ubuntu 24.04+ (this is ${PRETTY_NAME:-unknown})." ;;
esac
# Updates need the internet, so lift this script's own lockdown while it works.
if command -v nft >/dev/null; then
  nft delete table inet keystone 2>/dev/null || true
  # Put the lockdown back however this run ends.
  if [ "${KEYSTONE_FIREWALL:-1}" = 1 ] && [ -f /etc/nftables.conf ]; then
    trap 'nft -f /etc/nftables.conf 2>/dev/null || true' EXIT
  fi
fi

say "Installing packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# Debian creates the PostgreSQL cluster in the system locale, which a fresh container
# often leaves as C (SQL_ASCII). Protect's search database needs UTF-8.
mkdir -p /etc/postgresql-common/createcluster.d
echo "initdb_options = '--encoding=UTF8 --locale=C.UTF-8'" >/etc/postgresql-common/createcluster.d/keystone.conf
# ssl-cert first, so the PostgreSQL cluster is created with its TLS certificate.
apt-get install -y -qq --no-install-recommends ssl-cert >/dev/null
apt-get install -y -qq --no-install-recommends \
  ca-certificates curl ffmpeg git postgresql python3 python3-venv >/dev/null
# Protect connects to port 5432, so use the cluster there.
read -r pg_major pg_cluster < <(pg_lsclusters --no-header | awk '$3 == 5432 {print $1, $2; exit}') ||
  die "No PostgreSQL cluster uses port 5432, which Protect connects to. See: pg_lsclusters"
apt-get install -y -qq --no-install-recommends "postgresql-$pg_major-pgvector" >/dev/null
apt-get install -y -qq --no-install-recommends nftables zstd >/dev/null

if [ -n "${KEYSTONE_NVIDIA_DRIVER:-}" ]; then
  # The container shares the host's kernel driver. It needs the same version's user-space
  # libraries (libcuda, nvidia-smi) and no kernel module.
  if [ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)" != "$KEYSTONE_NVIDIA_DRIVER" ]; then
    say "Installing NVIDIA $KEYSTONE_NVIDIA_DRIVER user-space libraries"
    apt-get install -y -qq --no-install-recommends kmod >/dev/null
    run=$(mktemp --suffix=.run)
    curl -fsSL -o "$run" \
      "https://download.nvidia.com/XFree86/Linux-x86_64/$KEYSTONE_NVIDIA_DRIVER/NVIDIA-Linux-x86_64-$KEYSTONE_NVIDIA_DRIVER.run"
    sh "$run" --no-kernel-module --silent --no-questions --ui=none >/dev/null
    rm -f "$run"
  fi
  nvidia-smi -L || die "The container can't see the GPU. Check the /dev/nvidia* entries in /etc/pve/lxc/<id>.conf."
fi

if [ "${KEYSTONE_OLLAMA:-1}" = 1 ]; then
  if [ "$(/usr/local/bin/ollama --version 2>/dev/null | awk '{print "v" $NF}')" != "$OLLAMA_VERSION" ]; then
    say "Installing Ollama $OLLAMA_VERSION"
    tarball=$(mktemp)
    curl -fsSL -o "$tarball" \
      "https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/ollama-linux-amd64.tar.zst"
    echo "$OLLAMA_SHA256  $tarball" | sha256sum -c --quiet - || die "The Ollama download failed its SHA-256 check."
    rm -rf /usr/local/lib/ollama
    tar --zstd -xf "$tarball" -C /usr/local
    rm -f "$tarball"
  fi
  id ollama >/dev/null 2>&1 ||
    useradd --system --home-dir /var/lib/ollama --create-home --shell /usr/sbin/nologin ollama
  write_if_changed /etc/systemd/system/ollama.service 0644 root:root <<'UNIT' || true
[Unit]
Description=Ollama, the local vision model for Keystone
After=network-online.target

[Service]
User=ollama
Group=ollama
# Loopback only: Keystone is its only client.
Environment=OLLAMA_HOST=127.0.0.1:11434
Environment=OLLAMA_MODELS=/var/lib/ollama/models
ExecStart=/usr/local/bin/ollama serve
# The runner's system RAM grows over days of image requests; restart it at this cap
# rather than let it push the container into swap and stall Keystone.
MemoryMax=4G
Restart=always
RestartSec=3
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
UNIT
  systemctl daemon-reload
  systemctl enable --quiet ollama
  systemctl restart ollama
  for _ in $(seq 30); do
    curl -fsS -o /dev/null http://127.0.0.1:11434/api/version 2>/dev/null && break
    sleep 1
  done
  say "Pulling vision model $VISION_MODEL (several GB)"
  OLLAMA_HOST=127.0.0.1:11434 /usr/local/bin/ollama pull "$VISION_MODEL"
fi

say "Installing Keystone"
id keystone >/dev/null 2>&1 ||
  useradd --system --home-dir /var/lib/keystone --no-create-home --shell /usr/sbin/nologin keystone
mkdir -p "$APP_DIR"
if [ -n "${KEYSTONE_SRC:-}" ]; then
  rm -rf "$SRC_DIR"
  cp -a "$KEYSTONE_SRC" "$SRC_DIR"
else
  # Upstream's release tags don't carry this fork's changes, so follow the fork's main.
  ref=${KEYSTONE_REF:-main}
  if [ -d "$SRC_DIR/.git" ]; then
    git -C "$SRC_DIR" remote set-url origin "$REPO_URL"
    git -C "$SRC_DIR" fetch --quiet --depth 1 origin "$ref"
    git -C "$SRC_DIR" checkout --quiet --force FETCH_HEAD
  else
    rm -rf "$SRC_DIR"
    git clone --quiet --depth 1 --branch "$ref" "$REPO_URL" "$SRC_DIR"
  fi
fi
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --quiet --disable-pip-version-check --upgrade "${SRC_DIR}[mqtt]"

if [ ! -f "$CONFIG" ]; then
  say "Writing $CONFIG"
  write_config
fi

# Settings this script manages for Keystone; config.yaml can't override them.
write_if_changed "$UNIT" 0644 root:root <<EOF || true
[Unit]
Description=Keystone, a virtual AI Key and AI Port for UniFi Protect
Documentation=https://github.com/seeARMS/keystone
After=network-online.target postgresql.service
Wants=network-online.target postgresql.service

[Service]
User=keystone
Group=keystone
Environment=KEYSTONE_CONFIG=$CONFIG
Environment=KEYSTONE_STATE_DIR=/var/lib/keystone
Environment=KEYSTONE_DEVICE_SYNC_POSTGRES_PASSWORD=true
Environment="KEYSTONE_DEVICE_POSTGRES_ADMIN_URL=$ADMIN_URL"
ExecStart=$VENV/bin/keystone run
Restart=on-failure
RestartSec=5
StateDirectory=keystone
StateDirectoryMode=0700
# Binds the AI Port's adoption port, 443, without running as root.
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF

# Read settings back through Keystone's own loader with a clean environment so shell
# KEYSTONE_* variables can't differ from what the systemd unit will actually load.
read -r controller web_host web_port web_enabled vision_provider < <(env -i PATH="$PATH" KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" -c '
from keystone.config import load_config
c = load_config()
print(c.controller.host, c.web.bind_host or "127.0.0.1", c.web.port, int(c.web.enabled), c.vision.provider.lower())
') || die "Could not read $CONFIG."

say "Setting up PostgreSQL $pg_major/$pg_cluster for Find Anything"
pg_conf=/etc/postgresql/$pg_major/$pg_cluster
restart_pg=false
write_if_changed "$pg_conf/conf.d/keystone.conf" 0644 postgres:postgres <<'EOF' && restart_pg=true
# Managed by Keystone's install.sh. Protect connects over TLS on 5432 for Find Anything.
listen_addresses = '*'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
ssl_cert_file = '/etc/ssl/certs/ssl-cert-snakeoil.pem'
ssl_key_file = '/etc/ssl/private/ssl-cert-snakeoil.key'
EOF
case "$controller" in
  */*) cidr=$controller ;;
  *:*) cidr=$controller/128 ;;
  *[!0-9.]*) cidr=$controller ;;  # a hostname
  *) cidr=$controller/32 ;;
esac
{
  sed '/^# BEGIN keystone/,/^# END keystone/d' "$pg_conf/pg_hba.conf"
  printf '%s\n' "# BEGIN keystone: managed by install.sh from controller.host. Add other rules outside this block." \
    "hostssl unifi-protect   unifi-protect   $cidr   scram-sha-256" \
    "# END keystone"
} | write_if_changed "$pg_conf/pg_hba.conf" 0640 postgres:postgres && restart_pg=true
if $restart_pg; then
  systemctl restart "postgresql@$pg_major-$pg_cluster"
fi
if [ "$(pg -c "SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'")" != 1 ]; then
  [ "$(pg -c 'SHOW server_encoding')" = UTF8 ] ||
    die "PostgreSQL cluster $pg_major/$pg_cluster isn't UTF-8. Recreate it with: pg_dropcluster --stop $pg_major $pg_cluster && pg_createcluster --locale C.UTF-8 --start $pg_major $pg_cluster"
  pg -f "$SRC_DIR/docker/init-protect-db.sql"
fi
pg <<'EOF'
SET client_min_messages = warning;
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'keystone') THEN
    CREATE ROLE keystone LOGIN CREATEROLE;
  END IF;
END $$;
GRANT "unifi-protect" TO keystone WITH ADMIN TRUE, INHERIT FALSE, SET FALSE;
EOF

say "Downloading and verifying every model (about 3 GB the first time)"
install -d -m 0700 -o keystone -g keystone /var/lib/keystone
(cd / && runuser -u keystone -- env KEYSTONE_CONFIG="$CONFIG" KEYSTONE_STATE_DIR=/var/lib/keystone \
  "$VENV/bin/keystone" fetch-models) || die "Some models failed to download. Run this script again."

say "Starting Keystone"
systemctl daemon-reload
systemctl enable --quiet keystone
systemctl restart keystone
pid=$(systemctl show -p MainPID --value keystone)
case "$web_host" in 0.0.0.0 | :: | "") web_host=127.0.0.1 ;; esac
healthy=false
for _ in $(seq 450); do  # up to 15 minutes, for the model download on slow links
  sleep 2
  [ "$(systemctl show -p MainPID --value keystone)" = "$pid" ] || break  # it exited
  if [ "$web_enabled" = 1 ]; then
    curl -fsS -o /dev/null "http://$web_host:$web_port/healthz" 2>/dev/null && healthy=true && break
  elif systemctl is-active --quiet keystone; then
    healthy=true && break
  fi
done

ip=$(hostname -I | awk '{print $1}')
version=$("$VENV/bin/keystone" --version)
if ! $healthy; then
  journalctl -u keystone -n 20 --no-pager || true
  die "$version is installed but didn't start. Check controller.host in $CONFIG, then: journalctl -u keystone -f"
fi
say "$version is running on $ip"
if [ "${KEYSTONE_FIREWALL:-1}" = 1 ]; then
  # LAN-only lockdown. Inbound: Protect reaches the adoption, AI Port and database ports,
  # the LAN reaches discovery and SSH. Outbound: LAN only, never the internet.
  write_if_changed /etc/nftables.conf 0644 root:root <<NFT || true
#!/usr/sbin/nft -f
# Managed by Keystone's install.sh (KEYSTONE_FIREWALL=0 skips it). Run install.sh again to update.
flush ruleset
define LAN4 = { 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 169.254.0.0/16 }
define LAN6 = { fc00::/7, fe80::/10 }
table inet keystone {
  chain input {
    type filter hook input priority 0; policy drop;
    iif lo accept
    ct state established,related accept
    ip saddr $controller tcp dport { 443, 5432, 8080 } accept
    ip saddr \$LAN4 udp dport 10001 accept
    # Multicast discovery joins Ubiquiti's group; IGMP keeps switches forwarding it.
    ip protocol igmp accept
    ip saddr \$LAN4 tcp dport 22 accept
    ip6 saddr \$LAN6 tcp dport 22 accept
    meta l4proto { icmp, ipv6-icmp } accept
  }
  chain output {
    type filter hook output priority 0; policy drop;
    oif lo accept
    ct state established,related accept
    ip daddr \$LAN4 accept
    ip daddr 255.255.255.255 accept
    ip daddr 224.0.0.0/4 accept
    ip6 daddr \$LAN6 accept
    ip6 daddr ff00::/8 accept
  }
}
NFT
  systemctl enable --quiet nftables
  nft -f /etc/nftables.conf
  if curl -fsS -m 5 -o /dev/null https://github.com 2>/dev/null; then
    die "Firewall check failed: this machine can still reach the internet."
  fi
  echo "Firewall on: LAN only, no internet."
fi
if [ "$vision_provider" = disabled ]; then
  echo "Event descriptions are disabled. Find Anything and detections work without a vision server."
  echo "To enable descriptions later, set vision.provider, vision.base_url, and vision.model in $CONFIG."
else
  echo "Confirm vision.model in $CONFIG. For an OpenAI-compatible server, set vision.provider to openai-compatible."
fi
cat <<EOF

Next:
  1. In UniFi Protect, open UniFi Devices and adopt the AI Key named "keystone".
  2. Optional: set aiport.enabled: true in $CONFIG to pair ONVIF cameras.

Apply config changes: systemctl restart keystone
Dashboard: ssh -L 8088:127.0.0.1:8088 root@$ip, then open http://127.0.0.1:8088
Logs:      journalctl -u keystone -f
Update:    run this script again.
EOF
