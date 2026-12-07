#!/usr/bin/env bash
# Запуск демо для устройств в одной сети Wi-Fi на macOS.
set -euo pipefail

cd "$(dirname "$0")"

interface="${WIFI_INTERFACE:-}"
if [ -z "$interface" ]; then
  interface="$(networksetup -listallhardwareports 2>/dev/null | awk '
    /^Hardware Port: (Wi-Fi|AirPort)$/ { wifi = 1; next }
    wifi && /^Device: / { print $2; exit }
  ' || true)"
fi
interface="${interface:-en0}"
address="$(ipconfig getifaddr "$interface" 2>/dev/null || true)"
if [ -z "$address" ]; then
  echo "✗ Не удалось получить IPv4 для $interface. Подключись к Wi-Fi или укажи интерфейс через WIFI_INTERFACE." >&2
  exit 1
fi

export WEB_HOST="$address"
export PORT="${PORT:-8001}"
export RAG_PORT="${RAG_PORT:-3002}"
export RAG_STORAGE_DIR="$PWD/.rag-storage/wifi"

echo "→ Ссылка для устройств в этой сети Wi-Fi: http://$WEB_HOST:$PORT"
echo "→ У участников показа будет общая история бесед."
exec ./run.sh "$@"
