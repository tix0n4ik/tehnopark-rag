import os
import time

import requests
from dotenv import load_dotenv

from app.index import retrieve

load_dotenv()

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)

RAG_PROMPT_TEMPLATE = """Ты — ассистент, отвечающий на вопросы по теме "Искусственный интеллект и машинное обучение" на основе предоставленных фрагментов статей.

Отвечай ТОЛЬКО на основе текста ниже. Если в тексте нет ответа на вопрос — так и скажи, не придумывай.

Контекст:
{context}

Вопрос: {question}

Ответ:"""


MAX_RETRIES = 4
RETRYABLE_STATUS_CODES = {429, 500, 503}


def call_gemini(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (add it to код/.env)")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                GEMINI_URL,
                params={"key": api_key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=90,
            )
        except requests.exceptions.RequestException as exc:
            if attempt < MAX_RETRIES:
                wait = 15 * attempt
                print(f"  Gemini request failed ({exc.__class__.__name__}), retrying in {wait}s (attempt {attempt}/{MAX_RETRIES})...")
                time.sleep(wait)
                continue
            raise

        if resp.status_code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
            wait = 5 * attempt
            print(f"  Gemini {resp.status_code}, retrying in {wait}s (attempt {attempt}/{MAX_RETRIES})...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    raise AssertionError("unreachable")


def generate_baseline(question: str) -> str:
    """No retrieval - the LLM answers from its own knowledge only. Used for comparison."""
    return call_gemini(question)


def ask(question: str, top_k: int = 5) -> dict:
    """Full RAG pipeline: retrieve relevant chunks, then generate a grounded answer."""
    hits = retrieve(question, top_k=top_k)
    context = "\n\n".join(f"[{h['article']}]\n{h['text']}" for h in hits)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    answer = call_gemini(prompt)
    return {"question": question, "answer": answer, "sources": hits}


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "Что такое переобучение модели?"
    result = ask(question)
    print("ANSWER:", result["answer"])
    print("\nSOURCES:", [s["article"] for s in result["sources"]])
