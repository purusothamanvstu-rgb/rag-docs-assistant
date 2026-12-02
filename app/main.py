import time
from fastapi import FastAPI
from pydantic import BaseModel
from app.generate import answer

app = FastAPI(title="RAG Docs Assistant")

class Query(BaseModel):
    question: str
    k: int = 5

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(q: Query):
    t0 = time.time()
    out = answer(q.question, q.k)
    out["latency_s"] = round(time.time() - t0, 2)
    return out