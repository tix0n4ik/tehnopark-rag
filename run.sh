#!/usr/bin/env bash
# Запуск всего проекта одной командой:  ./run.sh            (корпус AI/ML)
#                                       ./run.sh manors     (корпус «Усадьбы Беларуси»)
# Шаги: venv → зависимости → проверка .env → (если нужно) скачать/нарезать/проиндексировать
# корпус → запустить FastAPI-сервер → открыть виджет в браузере.
set -euo pipefail

cd "$(dirname "$0")"

export CORPUS="${1:-${CORPUS:-ai_ml}}"
PORT="${PORT:-8000}"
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

# 4. Данные корпуса: chunks.json → индекс в ChromaDB
CHUNKS_FILE=$("$PY" -c "from app import corpus; print(corpus.get()['chunks_file'])")
if [ ! -f "$CHUNKS_FILE" ]; then
  echo "→ Нет $CHUNKS_FILE — скачиваю статьи и режу на чанки"
  "$PY" -m app.ingest
  "$PY" -m app.chunk
fi

INDEXED=$("$PY" -c "
import chromadb
from app import corpus
from app.index import CHROMA_DIR
name = corpus.get()['collection']
c = chromadb.PersistentClient(path=str(CHROMA_DIR))
print(c.get_collection(name).count() if name in [x.name for x in c.list_collections()] else 0)
")
if [ "$INDEXED" = "0" ]; then
  echo "→ Индекс для корпуса '$CORPUS' пуст — строю"
  "$PY" -m app.index
else
  echo "✓ Корпус '$CORPUS': в индексе $INDEXED чанков"
fi

# 5. Сервер + браузер
if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "✗ Порт $PORT уже занят (сервер уже запущен?). Освободи его или: PORT=8001 ./run.sh" >&2
  exit 1
fi

URL="http://127.0.0.1:$PORT"
echo "→ Сервер: $URL   (Swagger: $URL/docs)   Остановить: Ctrl+C"
[ -z "${NO_BROWSER:-}" ] && ( sleep 3 && open "$URL" ) &
exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
