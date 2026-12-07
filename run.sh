#!/usr/bin/env bash
# Запуск всего проекта одной командой:  ./run.sh            (корпус AI/ML)
#                                       ./run.sh manors     (корпус «Усадьбы Беларуси»)
# Шаги: зависимости → индекс Node.js → два локальных сервера → виджет.
set -euo pipefail

cd "$(dirname "$0")"

export CORPUS="${1:-${CORPUS:-ai_ml}}"
PORT="${PORT:-8000}"
WEB_HOST="${WEB_HOST:-127.0.0.1}"
export RAG_PORT="${RAG_PORT:-3001}"
PY=.venv/bin/python

# 1. Виртуальное окружение
if [ ! -x "$PY" ]; then
  echo "→ Создаю .venv"
  python3 -m venv .venv
fi

# 2. Зависимости (ставим, только если requirements.txt менялся с прошлой установки)
STAMP=.venv/.requirements.stamp
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  echo "→ Устанавливаю зависимости"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -r requirements.txt
  cp requirements.txt "$STAMP"
fi

# 3. Ключ LLM
if ! "$PY" -c 'import os, sys; from dotenv import dotenv_values; sys.exit(not (os.environ.get("OPENROUTER_API_KEY", dotenv_values(".env").get("OPENROUTER_API_KEY")) or "").strip())'; then
  echo "✗ В код/.env нет OPENROUTER_API_KEY — без него /ask не ответит." >&2
  exit 1
fi

# 4. Node.js и индекс корпуса
case "$CORPUS" in
  ai_ml) MANIFEST=data/raw_manifest.json ;;
  manors) MANIFEST=data/manors/raw_manifest.json ;;
  *) echo "✗ Неизвестный корпус: $CORPUS (ai_ml или manors)" >&2; exit 1 ;;
esac

for service_port in "$PORT" "$RAG_PORT"; do
  if lsof -iTCP:"$service_port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "✗ Порт $service_port занят. Укажи свободные PORT и RAG_PORT." >&2
    exit 1
  fi
done
if [[ "$PORT" == "$RAG_PORT" ]]; then
  echo "✗ PORT и RAG_PORT должны различаться." >&2
  exit 1
fi

command -v npm >/dev/null || { echo "✗ Для запуска нужны Node.js и npm." >&2; exit 1; }
NODE_STAMP=rag-js/node_modules/.package-lock.stamp
if [ ! -f "$NODE_STAMP" ] || ! cmp -s rag-js/package-lock.json "$NODE_STAMP"; then
  npm --prefix rag-js ci
  cp rag-js/package-lock.json "$NODE_STAMP"
fi

INDEX="rag-js/index/$CORPUS.json"
if [[ ! -s "$INDEX" || rag-js/src/embed.js -nt "$INDEX" || rag-js/src/chunk.js -nt "$INDEX" || "$MANIFEST" -nt "$INDEX" ]]; then
  if [ ! -f "$MANIFEST" ]; then
    "$PY" -m app.ingest
  fi
  npm --prefix rag-js run index
fi

# 5. Запуск и остановка обоих серверов
python_pid=
node_pid=
ollama_pid=
cleanup() {
  if [ -n "$python_pid" ]; then kill "$python_pid" 2>/dev/null || true; fi
  if [ -n "$node_pid" ]; then kill "$node_pid" 2>/dev/null || true; fi
  if [ -n "$ollama_pid" ]; then kill "$ollama_pid" 2>/dev/null || true; fi
  wait
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

VISION_MODEL="$("$PY" -c 'import os; from dotenv import dotenv_values; print((os.environ.get("OLLAMA_VISION_MODEL", dotenv_values(".env").get("OLLAMA_VISION_MODEL", "qwen3-vl:2b-instruct")) or "").strip())')"
export OLLAMA_VISION_MODEL=""
OLLAMA_TAGS_URL="http://127.0.0.1:11434/api/tags"
if [ -n "$VISION_MODEL" ]; then
  if ! curl --noproxy '*' -fsS --max-time 2 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then
    OLLAMA_BIN="$(command -v ollama || true)"
    if [ -x .ollama/runtime/ollama ] && [ -d .ollama/models ]; then
      OLLAMA_BIN="$PWD/.ollama/runtime/ollama"
      export OLLAMA_MODELS="${OLLAMA_MODELS:-$PWD/.ollama/models}"
    fi
    if [ -n "$OLLAMA_BIN" ]; then
      mkdir -p .ollama
      echo "→ Запускаю локальную Ollama"
      OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 "$OLLAMA_BIN" serve >.ollama/serve.log 2>&1 &
      ollama_pid=$!
      for attempt in 1 2 3 4 5 6 7 8 9 10; do
        if curl --noproxy '*' -fsS --max-time 1 "$OLLAMA_TAGS_URL" >/dev/null 2>&1; then break; fi
        if ! kill -0 "$ollama_pid" 2>/dev/null; then break; fi
        sleep 1
      done
    fi
  fi
  if curl --noproxy '*' -fsS --max-time 2 "$OLLAMA_TAGS_URL" 2>/dev/null | "$PY" -c '
import json, sys
try:
    models = json.load(sys.stdin)["models"]
    sys.exit(not any(model.get("name") == sys.argv[1] and not model.get("remote_model") for model in models))
except (ValueError, KeyError, TypeError):
    sys.exit(1)
' "$VISION_MODEL"; then
    export OLLAMA_VISION_MODEL="$VISION_MODEL"
    echo "→ Локальный анализ изображений: $VISION_MODEL"
  else
    echo "→ Локальная модель $VISION_MODEL недоступна. Для изображений работает OCR."
  fi
fi

node rag-js/src/server.js &
node_pid=$!
until curl --fail --silent --max-time 1 "http://127.0.0.1:$RAG_PORT/health" >/dev/null; do
  kill -0 "$node_pid" 2>/dev/null || { wait "$node_pid"; exit 1; }
  sleep 1
done

URL="http://$WEB_HOST:$PORT"
"$PY" -m uvicorn app.main:app --host "$WEB_HOST" --port "$PORT" &
python_pid=$!
until curl --fail --silent --max-time 1 "$URL/health" >/dev/null; do
  kill -0 "$python_pid" 2>/dev/null || { wait "$python_pid"; exit 1; }
  kill -0 "$node_pid" 2>/dev/null || { wait "$node_pid"; exit 1; }
  sleep 1
done

echo "→ Сервер: $URL   (Swagger: $URL/docs)   Остановить: Ctrl+C"
if [ -z "${NO_BROWSER:-}" ]; then open "$URL" || true; fi
while kill -0 "$node_pid" 2>/dev/null && kill -0 "$python_pid" 2>/dev/null; do
  sleep 1
done
if ! kill -0 "$node_pid" 2>/dev/null; then wait "$node_pid"; else wait "$python_pid"; fi
