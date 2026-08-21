"""Ad-hoc RAG over a user-uploaded text file.

Single-user local demo, not a multi-tenant service: there's one active
upload at a time, held in memory (module-level state), separate from the
persistent Chroma DB used for the fixed corpora.
"""

import chromadb

from app.chunk import chunk_article
from app.index import get_model

_state: dict = {"client": None, "collection": None, "filename": None}

# chromadb.EphemeralClient() caches its underlying in-memory system by settings
# (SharedSystemClient), so calling it again does NOT give a fresh store - it
# reuses the same one. Create the client once and replace the collection
# in-place on each upload instead of creating a "new" client per upload.
_client = chromadb.EphemeralClient()


def ingest_text(filename: str, text: str) -> int:
    pieces = chunk_article(text)
    if not pieces:
        raise ValueError("file has no extractable text")

    model = get_model()
    embeddings = model.encode(pieces).tolist()

    if "uploaded_doc" in [c.name for c in _client.list_collections()]:
        _client.delete_collection("uploaded_doc")
    collection = _client.create_collection("uploaded_doc")
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(pieces))],
        documents=pieces,
        embeddings=embeddings,
        metadatas=[{"chunk_index": i} for i in range(len(pieces))],
    )

    _state["collection"] = collection
    _state["filename"] = filename
    return len(pieces)


def is_active() -> bool:
    return _state["collection"] is not None


def filename() -> str | None:
    return _state["filename"]


def clear() -> None:
    _state["collection"] = None
    _state["filename"] = None


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    model = get_model()
    query_embedding = model.encode([query]).tolist()
    results = _state["collection"].query(query_embeddings=query_embedding, n_results=top_k)

    hits = []
    for doc, distance in zip(results["documents"][0], results["distances"][0]):
        hits.append({"text": doc, "article": filename(), "distance": distance})
    return hits
