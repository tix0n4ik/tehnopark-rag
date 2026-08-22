import json
import re

from app import corpus

_paths = corpus.get()
RAW_DIR = _paths["raw_dir"]
MANIFEST_FILE = _paths["manifest_file"]
CHUNKS_FILE = _paths["chunks_file"]

MAX_WORDS = 350
OVERLAP_WORDS = 60

# Wikipedia's plaintext extract API (explaintext=1) keeps "== Section =="
# headers as literal text instead of real markup. They carry no content and
# were leaking verbatim into LLM answers when a chunk happened to contain one.
WIKI_HEADER_RE = re.compile(r"=+\s*[^=\n]{1,80}?\s*=+")


def strip_wiki_headers(text: str) -> str:
    return WIKI_HEADER_RE.sub(" ", text)


def split_paragraphs(text: str) -> list[str]:
    return [
        cleaned
        for p in text.split("\n")
        if (cleaned := strip_wiki_headers(p).strip())
    ]


def chunk_article(text: str, max_words: int = MAX_WORDS, overlap_words: int = OVERLAP_WORDS) -> list[str]:
    """Paragraph-aware chunking with overlap: merges paragraphs up to max_words,
    carries the tail of a chunk into the next one so a boundary doesn't fully
    cut off context. Paragraphs longer than max_words are split with a sliding
    window (same overlap) since they can't be kept whole."""
    chunks: list[str] = []
    current: list[str] = []

    for para in split_paragraphs(text):
        para_words = para.split()

        if len(para_words) > max_words:
            if current:
                chunks.append(" ".join(current))
                current = []
            start = 0
            while start < len(para_words):
                end = start + max_words
                chunks.append(" ".join(para_words[start:end]))
                if end >= len(para_words):
                    break
                start = end - overlap_words
            continue

        if len(current) + len(para_words) > max_words and current:
            chunks.append(" ".join(current))
            overlap = current[-overlap_words:] if len(current) > overlap_words else current
            current = overlap + para_words
        else:
            current.extend(para_words)

    if current:
        chunks.append(" ".join(current))

    return chunks


def main() -> None:
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))

    all_chunks = []
    for requested_title, info in manifest.items():
        if info["status"] != "ok":
            continue
        file_path = RAW_DIR / info["file"]
        text = file_path.read_text(encoding="utf-8")
        pieces = chunk_article(text)

        for idx, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "id": f"{info['file']}::{idx}",
                    "article": info["resolved_title"],
                    "chunk_index": idx,
                    "text": piece,
                }
            )

    CHUNKS_FILE.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    word_counts = [len(c["text"].split()) for c in all_chunks]
    print(f"{len(all_chunks)} chunks from {len(manifest)} articles")
    print(f"chunk size: min={min(word_counts)} max={max(word_counts)} avg={sum(word_counts)//len(word_counts)}")


if __name__ == "__main__":
    main()
