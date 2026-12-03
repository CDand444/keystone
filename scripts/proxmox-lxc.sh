#!/usr/bin/env bash
# Create a Debian 13 LXC container on a Proxmox VE host and install Keystone in it.
# Run it as root in the Proxmox host's shell:
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/proxmox-lxc.sh)"
#
# It asks for your UniFi Protect controller's IP, optional vision model, and which
# optional features to enable, creates the container (2 cores, 4–6 GiB RAM, 16 GiB
# disk), and runs scripts/install.sh inside it.
# To update Keystone later, run install.sh again inside the container.
#
# Optional environment variables (for non-interactive installs):
#   KEYSTONE_CTID             Container ID (default: the next free ID)
#   KEYSTONE_STORAGE          Storage for the root disk (default: local-lvm, else first active)
#   KEYSTONE_BRIDGE           Network bridge (default: vmbr0)
#   KEYSTONE_VLAN             VLAN tag (default: none)
#   KEYSTONE_IP               Static IPv4 address in CIDR form, e.g. 192.0.2.50/24 (default: DHCP)
#   KEYSTONE_GATEWAY          Gateway for a static address
#   KEYSTONE_MEMORY           Container RAM in MiB (default: 4096, or 6144 if faces or AI Port enabled)
#   KEYSTONE_CONTROLLER_IP    UniFi Protect controller IPv4 address
#   KEYSTONE_VISION_PROVIDER  ollama | openai-compatible | openai | anthropic | disabled
#   KEYSTONE_VISION_BASE_URL  Vision server URL (empty disables event descriptions)
#   KEYSTONE_VISION_MODEL     Vision model name
#   KEYSTONE_VISION_API_KEY   API key for cloud or authenticated vision endpoints
#   KEYSTONE_OLLAMA_URL       Legacy fallback for KEYSTONE_VISION_BASE_URL when unset
#   KEYSTONE_STT_ENABLED      true/false — Speech-to-Text transcripts (interactive default: Y)
#   KEYSTONE_LPR_ENABLED      true/false — License plate recognition (interactive default: Y)
#   KEYSTONE_ENHANCE_ENABLED  true/false — Enhance Face with GFPGAN (interactive default: Y)
#   KEYSTONE_FACES_ENABLED    true/false — Face recognition, InsightFace non-commercial (default: N)
#   KEYSTONE_AIPORT_ENABLED   true/false — Virtual AI Port for ONVIF / legacy cameras (default: N)
#   KEYSTONE_REF              Git tag or branch passed to install.sh
set -euo pipefail

INSTALL_URL=https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/install.sh

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

ask() {  # ask PROMPT: prints the answer, read from the terminal
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -p "$1" answer </dev/tty
  printf '%s' "$answer"
}

ask_secret() {  # ask_secret PROMPT: reads a secret without echoing it
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -s -p "$1" answer </dev/tty
  printf '\n' >/dev/tty
  printf '%s' "$answer"
}

parse_bool() {
  case "$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')" in
    1 | true | yes | on | y) printf 'true' ;;
    0 | false | no | off | n) printf 'false' ;;
    *) die "Invalid boolean for $1: '$2' (expected true or false)." ;;
  esac
}

ask_yn() {
  local prompt=$1 default=$2 hint answer
  if [ "$default" = true ]; then hint="Y/n"; else hint="y/N"; fi
  while true; do
    answer=$(ask "  $prompt [$hint]: ")
    case "$(printf '%s' "$answer" | tr '[:upper:]' '[:lower:]')" in
      "") printf '%s' "$default"; return 0 ;;
      y | yes) printf 'true'; return 0 ;;
      n | no) printf 'false'; return 0 ;;
      *) printf '  Please enter y or n.\n' >&2 ;;
    esac
  done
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

env_controller=0
env_vision=0
if [ -n "${KEYSTONE_CONTROLLER_IP:-}" ]; then
  env_controller=1
  controller=$KEYSTONE_CONTROLLER_IP
else
  controller=$(ask "UniFi Protect controller IPv4 address: ")
fi
python3 -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$controller" 2>/dev/null ||
  die "Enter a single IPv4 address for the Protect controller (got '$controller')."

vision_provider=""
vision_url=""
vision_model=""
vision_api_key=""
if [ "${KEYSTONE_VISION_PROVIDER+x}" = x ] || [ "${KEYSTONE_VISION_BASE_URL+x}" = x ] || [ "${KEYSTONE_OLLAMA_URL+x}" = x ]; then
  env_vision=1
  vision_provider=$(printf '%s' "${KEYSTONE_VISION_PROVIDER:-}" | tr '[:upper:]' '[:lower:]')
  vision_url=${KEYSTONE_VISION_BASE_URL-${KEYSTONE_OLLAMA_URL-}}
  vision_model=${KEYSTONE_VISION_MODEL:-}
  vision_api_key=${KEYSTONE_VISION_API_KEY:-}
  case "$vision_provider" in
    "" | ollama | openai-compatible | openai | anthropic | disabled) ;;
    *) die "Invalid KEYSTONE_VISION_PROVIDER: '$vision_provider'." ;;
  esac
  if [ "$vision_provider" = disabled ]; then
    vision_url=""
    vision_model=""
    vision_api_key=""
  elif [ "$vision_provider" = openai ] || [ "$vision_provider" = anthropic ]; then
    if [ -z "$vision_url" ]; then
      if [ "$vision_provider" = openai ]; then
        vision_url="https://api.openai.com/v1"
      else
        vision_url="https://api.anthropic.com/v1"
      fi
    fi
    if [ -z "$vision_model" ]; then
      if [ "$vision_provider" = openai ]; then
        vision_model="gpt-4o-mini"
      else
        vision_model="claude-haiku-4-5"
      fi
    fi
  elif [ -z "$vision_url" ]; then
    vision_provider="disabled"
  else
    vision_provider=${vision_provider:-ollama}
  fi
else
  printf '\nEvent descriptions (AI Summary in Protect) need a vision model:\n'
  printf '  1) Ollama (local/LAN server)\n'
  printf '  2) OpenAI-compatible (LM Studio, oMLX, llama.cpp, vLLM)\n'
  printf '  3) OpenAI API (cloud)\n'
  printf '  4) Anthropic API (cloud)\n'
  printf '  5) Skip for now (Find Anything search still works without descriptions)\n'
  choice=$(ask "Vision provider [1-5, default 1]: ")
  case "$choice" in
    http://* | https://*)
      vision_provider="ollama"
      vision_url=$choice
      vision_model=$(ask "  Vision model [qwen3.5:9b]: ")
      vision_model=${vision_model:-qwen3.5:9b}
      ;;
    "" | 1 | ollama | OLLAMA)
      vision_url=$(ask "  Ollama URL (e.g. http://192.0.2.20:11434; Enter to skip descriptions): ")
      if [ -n "$vision_url" ]; then
        vision_provider="ollama"
        vision_model=$(ask "  Vision model [qwen3.5:9b]: ")
        vision_model=${vision_model:-qwen3.5:9b}
      else
        vision_provider="disabled"
      fi
      ;;
    2 | openai-compatible | OPENAI-COMPATIBLE)
      vision_url=$(ask "  Server base URL (e.g. http://192.0.2.20:1234/v1; Enter to skip descriptions): ")
      if [ -n "$vision_url" ]; then
        vision_provider="openai-compatible"
        vision_model=$(ask "  Model ID served by your server: ")
        [ -n "$vision_model" ] || die "Enter the model ID served by your OpenAI-compatible server."
        vision_api_key=$(ask_secret "  API key (Enter if not required): ")
      else
        vision_provider="disabled"
      fi
      ;;
    3 | openai | OPENAI)
      vision_api_key=$(ask_secret "  OpenAI API key (Enter to skip descriptions): ")
      if [ -n "$vision_api_key" ]; then
        vision_provider="openai"
        vision_url="https://api.openai.com/v1"
        vision_model=$(ask "  OpenAI model [gpt-4o-mini]: ")
        vision_model=${vision_model:-gpt-4o-mini}
      else
        vision_provider="disabled"
      fi
      ;;
    4 | anthropic | ANTHROPIC)
      vision_api_key=$(ask_secret "  Anthropic API key (Enter to skip descriptions): ")
      if [ -n "$vision_api_key" ]; then
        vision_provider="anthropic"
        vision_url="https://api.anthropic.com/v1"
        vision_model=$(ask "  Anthropic model [claude-haiku-4-5]: ")
        vision_model=${vision_model:-claude-haiku-4-5}
      else
        vision_provider="disabled"
      fi
      ;;
    5 | skip | SKIP | disabled | DISABLED | none | NONE)
      vision_provider="disabled"
      ;;
    *)
      die "Enter 1-5 to choose a vision provider (or 5 to skip descriptions)."
      ;;
  esac
fi
case "$vision_url" in "" | http://* | https://*) ;; *) die "The vision server URL must start with http:// or https://." ;; esac

interactive=1
if [ "$env_controller" = 1 ] && [ "$env_vision" = 1 ]; then
  interactive=0
fi

if [ "$interactive" = 1 ] && {
  [ -z "${KEYSTONE_STT_ENABLED:-}" ] || [ -z "${KEYSTONE_LPR_ENABLED:-}" ] ||
  [ -z "${KEYSTONE_ENHANCE_ENABLED:-}" ] || [ -z "${KEYSTONE_FACES_ENABLED:-}" ] ||
  [ -z "${KEYSTONE_AIPORT_ENABLED:-}" ]
}; then
  printf '\nOptional features (run locally on CPU; change anytime in config.yaml):\n' >&2
fi

resolve_feature() {
  local env_name=$1 default_yn=$2 label=$3
  local raw=${!env_name-}
  if [ -n "$raw" ]; then
    parse_bool "$env_name" "$raw"
  elif [ "$interactive" = 1 ]; then
    ask_yn "$label" "$default_yn"
  else
    printf 'false'
  fi
}

stt_enabled=$(resolve_feature KEYSTONE_STT_ENABLED true "Speech-to-Text event transcripts (local Whisper, ~0.3 GB RAM; transcribes camera mic audio)")
lpr_enabled=$(resolve_feature KEYSTONE_LPR_ENABLED true "License plate recognition (local OCR, ~0.15 GB RAM; adds plates to Known Vehicles)")
enhance_enabled=$(resolve_feature KEYSTONE_ENHANCE_ENABLED true "Enhance Face (GFPGAN; loads only when you click Enhance in Protect)")
faces_enabled=$(resolve_feature KEYSTONE_FACES_ENABLED false "Face recognition (InsightFace weights — non-commercial research license; ~0.4 GB RAM; check local biometric laws)")
aiport_enabled=$(resolve_feature KEYSTONE_AIPORT_ENABLED false "Virtual AI Port for third-party ONVIF / Scrypted / legacy UniFi cameras (binds port 443)")

default_memory=4096
if [ "$faces_enabled" = true ] || [ "$aiport_enabled" = true ]; then
  default_memory=6144
fi
memory=${KEYSTONE_MEMORY:-$default_memory}
case "$memory" in
  '' | *[!0-9]*) die "KEYSTONE_MEMORY must be a positive integer in MiB (got '$memory')." ;;
esac

say "Downloading the Debian 13 template"
pveam update >/dev/null
template=$(pveam available --section system | awk '{print $2}' |
  grep -E "^debian-13-standard_.*_$(dpkg --print-architecture)\.tar\.zst$" | sort -V | tail -n1)
[ -n "$template" ] || die "Proxmox's template list has no Debian 13 image."
pveam list "$template_storage" | grep -q "$template" || pveam download "$template_storage" "$template" >/dev/null

say "Creating container $ctid on $storage (${memory} MiB RAM)"
net="name=eth0,bridge=${KEYSTONE_BRIDGE:-vmbr0},ip=${KEYSTONE_IP:-dhcp}"
net+="${KEYSTONE_GATEWAY:+,gw=$KEYSTONE_GATEWAY}${KEYSTONE_VLAN:+,tag=$KEYSTONE_VLAN}"
pct create "$ctid" "$template_storage:vztmpl/$template" \
  --hostname keystone --unprivileged 1 --features nesting=1 --onboot 1 \
  --cores 2 --memory "$memory" --swap 512 --rootfs "$storage:16" --net0 "$net" \
  --tags keystone --description "Keystone, a virtual AI Key and AI Port for UniFi Protect: https://github.com/seeARMS/keystone" >/dev/null
pct start "$ctid"
for _ in $(seq 30); do
  pct exec "$ctid" -- getent hosts deb.debian.org >/dev/null 2>&1 && break
  sleep 2
done
pct exec "$ctid" -- getent hosts deb.debian.org >/dev/null 2>&1 ||
  die "Container $ctid has no network. Check its bridge, VLAN and DHCP, then run install.sh inside it."

say "Installing Keystone in container $ctid"
installer=""
setup_env=""
cleanup() {
  rm -f "${installer:-}" "${setup_env:-}"
  pct exec "$ctid" -- rm -f /root/.keystone-setup.env >/dev/null 2>&1 || true
}
trap cleanup EXIT

installer=$(mktemp)
curl -fsSL "$INSTALL_URL" -o "$installer"
pct push "$ctid" "$installer" /root/keystone-install.sh --perms 0755

setup_env=$(umask 077 && mktemp)
{
  printf 'export KEYSTONE_CONTROLLER_IP=%q\n' "$controller"
  printf 'export KEYSTONE_VISION_PROVIDER=%q\n' "$vision_provider"
  printf 'export KEYSTONE_VISION_BASE_URL=%q\n' "$vision_url"
  printf 'export KEYSTONE_VISION_MODEL=%q\n' "$vision_model"
  printf 'export KEYSTONE_VISION_API_KEY=%q\n' "$vision_api_key"
  printf 'export KEYSTONE_STT_ENABLED=%q\n' "$stt_enabled"
  printf 'export KEYSTONE_LPR_ENABLED=%q\n' "$lpr_enabled"
  printf 'export KEYSTONE_ENHANCE_ENABLED=%q\n' "$enhance_enabled"
  printf 'export KEYSTONE_FACES_ENABLED=%q\n' "$faces_enabled"
  printf 'export KEYSTONE_AIPORT_ENABLED=%q\n' "$aiport_enabled"
  if [ -n "${KEYSTONE_REF:-}" ]; then
    printf 'export KEYSTONE_REF=%q\n' "$KEYSTONE_REF"
  fi
} >"$setup_env"
pct push "$ctid" "$setup_env" /root/.keystone-setup.env --perms 0600
rm -f "$setup_env" "$installer"
setup_env=""
installer=""

pct exec "$ctid" -- env KEYSTONE_SETUP_ENV=/root/.keystone-setup.env bash /root/keystone-install.sh
echo "To update Keystone later, open the container (pct enter $ctid) and run the install.sh one-liner from the README."
