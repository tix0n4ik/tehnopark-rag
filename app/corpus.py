import os
from pathlib import Path

DATA_ROOT = Path(__file__).parent.parent / "data"

CORPUS = os.environ.get("CORPUS", "ai_ml")

_REGISTRY = {
    "ai_ml": {
        "topic_name": "Искусственный интеллект и машинное обучение",
        "titles_file": DATA_ROOT / "wikipedia_titles.txt",
        "raw_dir": DATA_ROOT / "raw",
        "manifest_file": DATA_ROOT / "raw_manifest.json",
        "chunks_file": DATA_ROOT / "chunks.json",
        "collection": "wikipedia_ai_ml",
        "eval_questions_file": DATA_ROOT / "eval_questions.json",
        "eval_results_file": DATA_ROOT / "eval_results.json",
    },
    "manors": {
        "topic_name": "Усадьбы и дворцово-парковые комплексы Беларуси",
        "titles_file": DATA_ROOT / "manors" / "wikipedia_titles.txt",
        "raw_dir": DATA_ROOT / "manors" / "raw",
        "manifest_file": DATA_ROOT / "manors" / "raw_manifest.json",
        "chunks_file": DATA_ROOT / "manors" / "chunks.json",
        "collection": "belarus_manors",
        "eval_questions_file": DATA_ROOT / "manors" / "eval_questions.json",
        "eval_results_file": DATA_ROOT / "manors" / "eval_results.json",
    },
}


def get(name: str = CORPUS) -> dict:
    """Paths/settings for the active corpus, selected via the CORPUS env var
    (default 'ai_ml'). Lets ingest/chunk/index/generate/eval run against either
    the primary AI/ML corpus or the 'manors' control corpus without duplicating
    the pipeline code."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown CORPUS={name!r}, expected one of {list(_REGISTRY)}")
    return _REGISTRY[name]
