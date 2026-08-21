from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.generate import ask as run_ask

app = FastAPI(title="Tehnopark RAG")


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
        result = run_ask(request.question)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LLM request failed: {exc}") from exc
    return AskResponse(answer=result["answer"], sources=[s["article"] for s in result["sources"]])
