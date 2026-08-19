import json
import time
from pathlib import Path

from app.generate import RAG_PROMPT_TEMPLATE, call_gemini, generate_baseline
from app.index import retrieve

DATA_DIR = Path(__file__).parent.parent / "data"
QUESTIONS_FILE = DATA_DIR / "eval_questions.json"
RESULTS_FILE = DATA_DIR / "eval_results.json"

TOP_K = 5
REQUEST_DELAY_SECONDS = 40  # free-tier quota recovers over ~10-15 min, not per-minute; space calls out


def recall_at_k(expected_article: str, hits: list[dict]) -> bool:
    return expected_article in {h["article"] for h in hits}


def run_eval() -> list[dict]:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    results = []
    done_ids = set()
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        done_ids = {r["id"] for r in results}
        if done_ids:
            print(f"Resuming: {len(done_ids)}/{len(questions)} questions already have results, skipping them.")

    for i, q in enumerate(questions, 1):
        if q["id"] in done_ids:
            continue
        print(f"[{i}/{len(questions)}] {q['question']}")

        hits = retrieve(q["question"], top_k=TOP_K)
        hit = recall_at_k(q["expected_article"], hits)

        context = "\n\n".join(f"[{h['article']}]\n{h['text']}" for h in hits)
        rag_prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=q["question"])
        rag_answer = call_gemini(rag_prompt)
        time.sleep(REQUEST_DELAY_SECONDS)

        baseline_answer = generate_baseline(q["question"])
        time.sleep(REQUEST_DELAY_SECONDS)

        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "expected_article": q["expected_article"],
                "expected_answer": q["expected_answer"],
                "retrieved_articles": [h["article"] for h in hits],
                "recall_hit": hit,
                "rag_answer": rag_answer,
                "baseline_answer": baseline_answer,
                "rag_correct": None,
                "baseline_correct": None,
                "notes": "",
            }
        )
        RESULTS_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    hits_count = sum(r["recall_hit"] for r in results)
    print(f"\nRecall@{TOP_K}: {hits_count}/{len(results)} ({hits_count / len(results):.0%})")
    print(f"Results saved to {RESULTS_FILE}")
    print("Next: fill in rag_correct / baseline_correct (true/false) by manually comparing each answer to expected_answer.")

    return results


if __name__ == "__main__":
    run_eval()
