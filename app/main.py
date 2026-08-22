from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import upload as upload_store
from app.chunk import strip_wiki_headers
from app.generate import OPENROUTER_MODEL, build_prompt, call_llm, split_answer_and_sources
from app.generate import ask as run_ask

MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB — enough for a text document, keeps CPU embedding time reasonable

app = FastAPI(title="Tehnopark RAG")


@app.middleware("http")
async def no_cache(request: Request, call_next):
    """Local dev tool, not a production site: browser caching of the widget's
    HTML/JS has repeatedly caused stale-page confusion after edits (users
    seeing an old version even after a normal refresh). Disable it outright."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    try:
        if upload_store.is_active():
            hits = upload_store.retrieve(request.question)
            context = "\n\n".join(f"[{h['article']}]\n{strip_wiki_headers(h['text'])}" for h in hits)
            names = ", ".join(f"«{f}»" for f in upload_store.filenames())
            topic = f"загруженные файлы: {names}"
            prompt = build_prompt(topic, context, request.question)
            raw = call_llm(prompt)
            answer, sources = split_answer_and_sources(raw, [h["article"] for h in hits])
        else:
            result = run_ask(request.question)
            answer = result["answer"]
            sources = result["sources"]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LLM request failed: {exc}") from exc

    return AskResponse(answer=answer, sources=sources)


class UploadResponse(BaseModel):
    filename: str
    chunks: int


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile) -> UploadResponse:
    if not file.filename.lower().endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="only .txt and .md files are supported")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail=f"file too large (max {MAX_UPLOAD_BYTES // 1024} KB)")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="file must be UTF-8 text")

    try:
        chunk_count = upload_store.ingest_text(file.filename, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(filename=file.filename, chunks=chunk_count)


class StatusResponse(BaseModel):
    mode: str
    files: list[str]
    model: str


@app.get("/status", response_model=StatusResponse)
def status() -> StatusResponse:
    if upload_store.is_active():
        return StatusResponse(mode="upload", files=upload_store.filenames(), model=OPENROUTER_MODEL)
    return StatusResponse(mode="corpus", files=[], model=OPENROUTER_MODEL)


@app.post("/reset")
def reset() -> dict[str, str]:
    upload_store.clear()
    return {"status": "ok"}


class RemoveRequest(BaseModel):
    filename: str


@app.post("/remove")
def remove(request: RemoveRequest) -> dict[str, str]:
    upload_store.remove_file(request.filename)
    return {"status": "ok"}


# Mounted last so it doesn't shadow the API routes above.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
