from fastapi import FastAPI

app = FastAPI(title="Tehnopark RAG")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
