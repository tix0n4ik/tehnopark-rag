import os
import time

import requests
from dotenv import load_dotenv

from app import corpus
from app.chunk import strip_wiki_headers
from app.index import retrieve

load_dotenv()

OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

TOPIC_NAME = corpus.get()["topic_name"]


CITATION_MARKER = "ИСПОЛЬЗОВАНО:"


def build_prompt(topic: str, context: str, question: str) -> str:
    return f"""Ты — ассистент, отвечающий на вопросы по теме "{topic}".

Отвечай ТОЛЬКО на основе текста ниже, не придумывай факты. Если ответа там нет — коротко скажи, что в источниках/файлах об этом ничего нет. Не используй слова "фрагмент" и "контекст" — говори "источники" или "файлы".

Текст (каждый кусок отмечен названием источника в квадратных скобках):
{context}

Вопрос: {question}

Сначала дай ответ. Затем, с новой строки, напиши "{CITATION_MARKER}" и перечисли через запятую только те названия источников (из квадратных скобок выше), на которых реально основан ответ. Если ответа не нашлось, напиши "{CITATION_MARKER} нет".

Ответ:"""


def split_answer_and_sources(raw: str, available: list[str]) -> tuple[str, list[str]]:
    """Strip the trailing citation line from the LLM reply and use it to filter
    `available` (all retrieved articles) down to the ones actually cited, so the
    UI doesn't show every retrieved file as a "source" regardless of use."""
    if CITATION_MARKER not in raw:
        return raw.strip(), available

    answer, _, cited_part = raw.rpartition(CITATION_MARKER)
    cited = [article for article in dict.fromkeys(available) if article in cited_part]
    return answer.strip(), cited


MAX_RETRIES = 4
RETRYABLE_STATUS_CODES = {429, 500, 502, 503}


def call_llm(prompt: str) -> str:
    """Free-tier LLM call via OpenRouter (currently openai/gpt-oss-20b:free)."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (add it to код/.env)")

    for attempt in range(1, MAX_RETRIES + 1):
        wait = 15 * attempt

        try:
            resp = requests.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": OPENROUTER_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=90,
            )
        except requests.exceptions.RequestException as exc:
            if attempt < MAX_RETRIES:
                print(f"  OpenRouter request failed ({exc.__class__.__name__}), retrying in {wait}s (attempt {attempt}/{MAX_RETRIES})...")
                time.sleep(wait)
                continue
            raise

        if resp.status_code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
            print(f"  OpenRouter {resp.status_code}, retrying in {wait}s (attempt {attempt}/{MAX_RETRIES})...")
            time.sleep(wait)
            continue
        if not resp.ok:
            # raise_for_status() only says "404 Not Found for url"; the real
            # reason (e.g. "model is unavailable for free") is in the body.
            try:
                reason = resp.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                reason = resp.text[:300]
            raise RuntimeError(f"OpenRouter {resp.status_code} (model {OPENROUTER_MODEL}): {reason}")
        data = resp.json()

        # OpenRouter sometimes returns HTTP 200 with an {"error": ...} body
        # instead of "choices" when the upstream free-tier provider is overloaded.
        if "choices" not in data:
            if attempt < MAX_RETRIES:
                print(f"  OpenRouter 200 with no choices ({data.get('error')}), retrying in {wait}s (attempt {attempt}/{MAX_RETRIES})...")
                time.sleep(wait)
                continue
            raise RuntimeError(f"OpenRouter response had no 'choices' after {MAX_RETRIES} attempts: {data}")

        return data["choices"][0]["message"]["content"].strip()

    raise AssertionError("unreachable")


def generate_baseline(question: str) -> str:
    """No retrieval - the LLM answers from its own knowledge only. Used for comparison."""
    return call_llm(question)


def ask(question: str, top_k: int = 5) -> dict:
    """Full RAG pipeline: retrieve relevant chunks, then generate a grounded answer."""
    hits = retrieve(question, top_k=top_k)
    context = "\n\n".join(f"[{h['article']}]\n{strip_wiki_headers(h['text'])}" for h in hits)
    prompt = build_prompt(TOPIC_NAME, context, question)
    raw = call_llm(prompt)
    answer, sources = split_answer_and_sources(raw, [h["article"] for h in hits])
    return {"question": question, "answer": answer, "sources": sources}


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "Что такое переобучение модели?"
    result = ask(question)
    print("ANSWER:", result["answer"])
    print("\nSOURCES:", result["sources"])
