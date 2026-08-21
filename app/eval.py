import json
import os
import time

from app import corpus
from app.generate import RAG_PROMPT_TEMPLATE, call_llm, generate_baseline
from app.index import retrieve

_paths = corpus.get()
QUESTIONS_FILE = _paths["eval_questions_file"]

TOP_K = int(os.environ.get("TOP_K", "5"))
# Non-default TOP_K writes to its own file so k=5 results (already graded) aren't overwritten.
RESULTS_FILE = (
    _paths["eval_results_file"]
    if TOP_K == 5
    else _paths["eval_results_file"].with_stem(_paths["eval_results_file"].stem + f"_k{TOP_K}")
)
REQUEST_DELAY_SECONDS = 3  # OpenRouter free-tier: 20 req/min, 50 req/day without added credits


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
        rag_answer = call_llm(rag_prompt)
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
