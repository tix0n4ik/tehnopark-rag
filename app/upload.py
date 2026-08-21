"""Ad-hoc RAG over user-uploaded text files.

Single-user local demo, not a multi-tenant service: all active uploads are
held in memory (module-level state) in one shared collection, separate from
the persistent Chroma DB used for the fixed corpora.
"""

import chromadb

from app.chunk import chunk_article
from app.index import get_model

COLLECTION_NAME = "uploaded_docs"

_state: dict = {"collection": None, "chunk_counts": {}}

# chromadb.EphemeralClient() caches its underlying in-memory system by settings
# (SharedSystemClient), so calling it again does NOT give a fresh store - it
# reuses the same one. Create the client once at module load instead.
_client = chromadb.EphemeralClient()


def _get_collection():
    if _state["collection"] is None:
        if COLLECTION_NAME in [c.name for c in _client.list_collections()]:
            _client.delete_collection(COLLECTION_NAME)
        _state["collection"] = _client.create_collection(COLLECTION_NAME)
    return _state["collection"]


def ingest_text(filename: str, text: str) -> int:
    pieces = chunk_article(text)
    if not pieces:
        raise ValueError("file has no extractable text")

    model = get_model()
    embeddings = model.encode(pieces).tolist()

    collection = _get_collection()
    if filename in _state["chunk_counts"]:
        _remove_from_collection(collection, filename)

    collection.add(
        ids=[f"{filename}::{i}" for i in range(len(pieces))],
        documents=pieces,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk_index": i} for i in range(len(pieces))],
    )

    _state["chunk_counts"][filename] = len(pieces)
    return len(pieces)


def _remove_from_collection(collection, filename: str) -> None:
    existing = collection.get(where={"filename": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def remove_file(filename: str) -> None:
    if filename not in _state["chunk_counts"]:
        return
    _remove_from_collection(_state["collection"], filename)
    del _state["chunk_counts"][filename]
    if not _state["chunk_counts"]:
        clear()


def is_active() -> bool:
    return bool(_state["chunk_counts"])


def filenames() -> list[str]:
    return list(_state["chunk_counts"])


def clear() -> None:
    if _state["collection"] is not None:
        _client.delete_collection(COLLECTION_NAME)
    _state["collection"] = None
    _state["chunk_counts"] = {}


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    model = get_model()
    query_embedding = model.encode([query]).tolist()
    results = _state["collection"].query(query_embeddings=query_embedding, n_results=top_k)

    hits = []
    for doc, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        hits.append({"text": doc, "article": meta["filename"], "distance": distance})
    return hits
