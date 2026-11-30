#!/usr/bin/env bash
# Запуск всего проекта одной командой:  ./run.sh            (корпус AI/ML)
#                                       ./run.sh manors     (корпус «Усадьбы Беларуси»)
# Шаги: зависимости → индекс Node.js → два локальных сервера → виджет.
set -euo pipefail

cd "$(dirname "$0")"

export CORPUS="${1:-${CORPUS:-ai_ml}}"
PORT="${PORT:-8000}"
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
if ! grep -q '^OPENROUTER_API_KEY=.\+' .env 2>/dev/null; then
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
cleanup() {
  if [ -n "$python_pid" ]; then kill "$python_pid" 2>/dev/null || true; fi
  if [ -n "$node_pid" ]; then kill "$node_pid" 2>/dev/null || true; fi
  wait
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

node rag-js/src/server.js &
node_pid=$!
until curl --fail --silent --max-time 1 "http://127.0.0.1:$RAG_PORT/health" >/dev/null; do
  kill -0 "$node_pid" 2>/dev/null || { wait "$node_pid"; exit 1; }
  sleep 1
done

URL="http://127.0.0.1:$PORT"
"$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" &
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
