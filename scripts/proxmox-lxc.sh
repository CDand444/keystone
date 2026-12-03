#!/usr/bin/env bash
# Create a Debian 13 LXC container on a Proxmox VE host and install Keystone in it.
# Run it as root in the Proxmox host's shell:
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/CDand444/keystone/main/scripts/proxmox-lxc.sh)"
#
# It asks for your UniFi Protect controller's IP, creates the container (4 cores, 12 GiB RAM,
# 64 GiB disk), passes the host's NVIDIA GPU through if it has one, and runs scripts/install.sh
# inside it. That installs Keystone with a built-in Ollama, downloads every model, turns on
# offline mode and firewalls the container to the LAN.
# To update Keystone later, run install.sh again inside the container.
#
# Optional environment variables:
#   KEYSTONE_CTID     Container ID (default: the next free ID)
#   KEYSTONE_STORAGE  Storage for the root disk (default: local-lvm, else the first that holds containers)
#   KEYSTONE_BRIDGE   Network bridge (default: vmbr0)
#   KEYSTONE_VLAN     VLAN tag (default: none)
#   KEYSTONE_IP       Static IPv4 address in CIDR form, e.g. 192.0.2.50/24 (default: DHCP)
#   KEYSTONE_GATEWAY  Gateway for a static address
#   KEYSTONE_CORES / KEYSTONE_MEMORY / KEYSTONE_DISK  (default: 4 / 12288 MiB / 64 GiB)
#   KEYSTONE_GPU      nvidia (default when the host has /dev/nvidia0) or none
#   KEYSTONE_CONTROLLER_IP, KEYSTONE_REF, KEYSTONE_VISION_MODEL, KEYSTONE_OLLAMA and
#   KEYSTONE_FIREWALL are passed to install.sh.
set -euo pipefail

REF=${KEYSTONE_REF:-main}
INSTALL_URL=https://raw.githubusercontent.com/CDand444/keystone/$REF/scripts/install.sh

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

ask() {  # ask PROMPT: prints the answer, read from the terminal
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -p "$1" answer </dev/tty
  printf '%s' "$answer"
}

first_storage() {  # first_storage CONTENT PREFERRED: an active storage for CONTENT
  local all
  all=$(pvesm status --content "$1" | awk 'NR > 1 && $3 == "active" {print $1}')
  grep -x "$2" <<<"$all" || head -n1 <<<"$all"
}

command -v pct >/dev/null || die "Run this on a Proxmox VE host. Inside a container or VM, use install.sh instead."
[ "$(id -u)" -eq 0 ] || die "Run this as root."

ctid=${KEYSTONE_CTID:-$(pvesh get /cluster/nextid)}
storage=${KEYSTONE_STORAGE:-$(first_storage rootdir local-lvm)}
template_storage=$(first_storage vztmpl local)
[ -n "$storage" ] || die "No active storage holds containers. Set KEYSTONE_STORAGE."
[ -n "$template_storage" ] || die "No active storage holds container templates."

controller=${KEYSTONE_CONTROLLER_IP:-$(ask "UniFi Protect controller IPv4 address: ")}
python3 -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$controller" 2>/dev/null ||
  die "Enter a single IPv4 address for the Protect controller (got '$controller')."

gpu=${KEYSTONE_GPU:-$([ -e /dev/nvidia0 ] && echo nvidia || echo none)}
driver=""
gpu_devs=()
if [ "$gpu" = nvidia ]; then
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1) ||
    die "KEYSTONE_GPU=nvidia, but nvidia-smi doesn't work on this host. Install the NVIDIA driver on Proxmox first."
  # Ollama needs the unified-memory device, which only appears once its module is loaded.
  [ -e /dev/nvidia-uvm ] || nvidia-modprobe -u -c=0 2>/dev/null || modprobe nvidia-uvm 2>/dev/null || true
  for dev in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
    [ -e "$dev" ] && gpu_devs+=("--dev$((${#gpu_devs[@]} / 2))" "$dev,mode=0666")
  done
  [ -e /dev/nvidia-uvm ] ||
    die "/dev/nvidia-uvm is missing. Run 'nvidia-modprobe -u -c=0' on the host (and add it to boot), then retry."
  say "Passing NVIDIA GPU through (driver $driver)"
fi

say "Downloading the Debian 13 template"
pveam update >/dev/null
template=$(pveam available --section system | awk '{print $2}' |
  grep -E "^debian-13-standard_.*_$(dpkg --print-architecture)\.tar\.zst$" | sort -V | tail -n1)
[ -n "$template" ] || die "Proxmox's template list has no Debian 13 image."
pveam list "$template_storage" | grep -q "$template" || pveam download "$template_storage" "$template" >/dev/null

say "Creating container $ctid on $storage"
net="name=eth0,bridge=${KEYSTONE_BRIDGE:-vmbr0},ip=${KEYSTONE_IP:-dhcp}"
net+="${KEYSTONE_GATEWAY:+,gw=$KEYSTONE_GATEWAY}${KEYSTONE_VLAN:+,tag=$KEYSTONE_VLAN}"
pct create "$ctid" "$template_storage:vztmpl/$template" \
  --hostname keystone --unprivileged 1 --features nesting=1 --onboot 1 \
  --cores "${KEYSTONE_CORES:-4}" --memory "${KEYSTONE_MEMORY:-12288}" --swap 512 \
  --rootfs "$storage:${KEYSTONE_DISK:-64}" --net0 "$net" "${gpu_devs[@]}" \
  --tags keystone --description "Keystone, a virtual AI Key and AI Port for UniFi Protect: https://github.com/seeARMS/keystone" >/dev/null
pct start "$ctid"
for _ in $(seq 30); do
  pct exec "$ctid" -- getent hosts deb.debian.org >/dev/null 2>&1 && break
  sleep 2
done
pct exec "$ctid" -- getent hosts deb.debian.org >/dev/null 2>&1 ||
  die "Container $ctid has no network. Check its bridge, VLAN and DHCP, then run install.sh inside it."

say "Installing Keystone in container $ctid"
installer=$(mktemp)
curl -fsSL "$INSTALL_URL" -o "$installer"
pct push "$ctid" "$installer" /root/keystone-install.sh --perms 0755
rm -f "$installer"
pct exec "$ctid" -- env KEYSTONE_CONTROLLER_IP="$controller" KEYSTONE_REF="$REF" \
  KEYSTONE_NVIDIA_DRIVER="$driver" \
  ${KEYSTONE_VISION_MODEL:+KEYSTONE_VISION_MODEL="$KEYSTONE_VISION_MODEL"} \
  ${KEYSTONE_OLLAMA:+KEYSTONE_OLLAMA="$KEYSTONE_OLLAMA"} \
  ${KEYSTONE_FIREWALL:+KEYSTONE_FIREWALL="$KEYSTONE_FIREWALL"} \
  bash /root/keystone-install.sh
echo "To update Keystone later, open the container (pct enter $ctid) and run the install.sh one-liner from the README."
