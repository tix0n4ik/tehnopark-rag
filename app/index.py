import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app import corpus

_paths = corpus.get()
CHUNKS_FILE = _paths["chunks_file"]
# Chroma persistent dir is shared across corpora; each corpus gets its own
# collection inside it (see COLLECTION_NAME) so they don't mix.
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = _paths["collection"]

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION_NAME)


def build_index() -> None:
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    model = get_model()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    client.delete_collection(COLLECTION_NAME) if COLLECTION_NAME in [
        c.name for c in client.list_collections()
    ] else None
    collection = client.create_collection(COLLECTION_NAME)

    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32).tolist()

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"article": c["article"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    print(f"Indexed {collection.count()} chunks into '{COLLECTION_NAME}'")


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    model = get_model()
    collection = get_collection()
    query_embedding = model.encode([query]).tolist()

    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    hits = []
    for doc, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        hits.append({"text": doc, "article": meta["article"], "distance": distance})
    return hits


if __name__ == "__main__":
    build_index()
