import hashlib
import shutil
import time
from pathlib import Path
import fitz
import pdfplumber
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from app.generate import answer
from app.ingest import chunk_text, table_to_markdown, index_chunks, client

app = FastAPI(title="RAG Docs Assistant")

class Query(BaseModel):
    question: str
    k: int = 5

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(q: Query):
    t0 = time.time()
    out = answer(q.question, q.k)
    out["latency_s"] = round(time.time() - t0, 2)
    return out

@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    print(f"[UPLOAD] Receiving {file.filename}...")
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    dest = data_dir / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    f_hash = _file_sha256(dest)
    col = client.get_or_create_collection("docs")

    if col.get(where={"file_hash": f_hash}, limit=1)["ids"]:
        return {
            "status": "duplicate",
            "filename": file.filename,
            "chunks_indexed": 0,
            "message": "This exact PDF is already indexed.",
        }

    col.delete(where={"source": file.filename})

    # 1. Extract text ONLY from the uploaded PDF
    chunks = []
    with fitz.open(dest) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if len(text) > 50:
                for j, c in enumerate(chunk_text(text, size=800, overlap=120)):
                    chunks.append({
                        "id": f"{file.filename}-p{i + 1}-c{j}",
                        "text": c,
                        "source": file.filename,
                        "page": i + 1,
                    })

    # 2. Extract tables ONLY from the uploaded PDF
    with pdfplumber.open(dest) as pdf:
        for i, page in enumerate(pdf.pages):
            for t_idx, table in enumerate(page.extract_tables() or []):
                md = table_to_markdown(table)
                if len(md) > 30:
                    chunks.append({
                        "id": f"{file.filename}-p{i + 1}-table{t_idx}",
                        "text": f"Table from {file.filename} (page {i + 1}):\n{md}",
                        "source": file.filename,
                        "page": i + 1,
                    })

    print(f"[UPLOAD] Embedding {len(chunks)} chunks...")
    index_chunks(chunks)

    if chunks:
        col.update(
            ids=[c["id"] for c in chunks],
            metadatas=[{"source": c["source"], "page": c["page"], "file_hash": f_hash} for c in chunks],
        )

    print(f"[UPLOAD] Done: {file.filename}")
    return {"status": "indexed", "filename": file.filename, "chunks_indexed": len(chunks)}