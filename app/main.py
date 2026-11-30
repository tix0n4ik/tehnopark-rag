import json
import os
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB — enough for a text document, keeps CPU embedding time reasonable
RAG_URL = f"http://127.0.0.1:{int(os.environ.get('RAG_PORT', '3001'))}"

app = FastAPI(title="Tehnopark RAG")


def request_rag(
    method: str, endpoint: str, payload: dict | None = None, *, timeout: int = 5
) -> dict:
    error_prefix = "LLM request failed" if endpoint == "/ask" else "RAG request failed"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    try:
        response = requests.request(
            method,
            RAG_URL + endpoint,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else None,
            timeout=(2, timeout),
        )
        result = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"{error_prefix}: {exc}") from exc

    if not isinstance(result, dict):
        raise HTTPException(status_code=503, detail=f"{error_prefix}: invalid response")
    if response.status_code == 400:
        raise HTTPException(status_code=400, detail=result.get("detail", "invalid request"))
    if not response.ok:
        detail = result.get("detail", response.reason)
        raise HTTPException(status_code=503, detail=f"{error_prefix}: {detail}")
    return result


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
    return request_rag("GET", "/health")


class ChatTurn(BaseModel):
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=2000)


class AskRequest(BaseModel):
    question: str
    history: list[ChatTurn] = Field(default_factory=list, max_length=4)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    return AskResponse(**request_rag("POST", "/ask", request.model_dump(), timeout=480))


class UploadResponse(BaseModel):
    filename: str
    chunks: int


@app.post("/upload", response_model=UploadResponse)
def upload_file(file: UploadFile) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="only .txt and .md files are supported")

    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail=f"file too large (max {MAX_UPLOAD_BYTES // 1024} KB)")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="file must be UTF-8 text")

    result = request_rag("POST", "/ingest", {"filename": file.filename, "text": text}, timeout=600)
    return UploadResponse(**result)


class StatusResponse(BaseModel):
    mode: str
    files: list[str]
    model: str


@app.get("/status", response_model=StatusResponse)
def status() -> StatusResponse:
    return StatusResponse(**request_rag("GET", "/status"))


@app.post("/reset")
def reset() -> dict[str, str]:
    return request_rag("POST", "/reset")


class RemoveRequest(BaseModel):
    filename: str


@app.post("/remove")
def remove(request: RemoveRequest) -> dict[str, str]:
    return request_rag("POST", "/remove", {"filename": request.filename})


# Mounted last so it doesn't shadow the API routes above.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
