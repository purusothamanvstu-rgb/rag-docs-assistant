import re
import pdfplumber
import pymupdf as fitz
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import hashlib

load_dotenv()

# 1. Text cleaning: remove repeated headers/footers, page numbers, and hyphenated breaks
def clean_text(text):
    text = re.sub(r"-\n", "", text)  # rejoin hyphenated words across line breaks
    # Remove standalone page numbers (e.g., "12", "Page 12 of 60", "- 12 -", "iv")
    text = re.sub(r"(?m)^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|-?\s*\d+\s*-?|[ivxlcdm]+)\s*$", "", text, flags=re.IGNORECASE)
    # Remove common repeated report headers/footers (customize patterns for your PDFs if needed)
    text = re.sub(r"(?m)^\s*(?:CHAPTER\s+\d+|Department of Electronics.*|Mini Project Report.*)\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse excessive blank lines
    return text.strip()

# 2. Paragraph & sentence-aware chunking with configurable size and overlap
def _split_long_block(block, size, overlap):
    """Splits a single oversized paragraph on sentence boundaries, falling back to fixed slices."""
    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts, current = [], ""
    step = max(1, size - overlap)

    for sent in sentences:
        if len(sent) > size:
            if current:
                parts.append(current)
                current = ""
            for i in range(0, len(sent), step):
                parts.append(sent[i:i + size])
        elif len(current) + len(sent) + 1 <= size:
            current = f"{current} {sent}".strip()
        else:
            parts.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail} {sent}".strip() if len(tail) + len(sent) + 1 <= size else sent

    if current:
        parts.append(current)
    return parts

def chunk_text(text, size=800, overlap=120):
    text = clean_text(text)
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units = []
    for para in paragraphs:
        if len(para) <= size:
            units.append(para)
        else:
            units.extend(_split_long_block(para, size, overlap))

    chunks, current = [], ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + len(unit) + 2 <= size:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{unit}".strip() if tail and len(tail) + len(unit) + 2 <= size else unit

    if current:
        chunks.append(current)
    return chunks

# 3. Table extraction: convert each PDF table into a standalone Markdown chunk
def table_to_markdown(table):
    rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table if any(row)]
    if len(rows) < 2:
        return ""
    header = "| " + " | ".join(rows[0]) + " |"
    separator = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
    return f"{header}\n{separator}\n{body}"

def extract_tables(folder="data"):
    table_chunks = []
    for pdf_path in Path(folder).glob("*.pdf"):
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                for t_idx, table in enumerate(page.extract_tables() or []):
                    md = table_to_markdown(table)
                    if len(md) > 30:
                        table_chunks.append({
                            "id": f"{pdf_path.name}-p{i + 1}-table{t_idx}",
                            "text": f"Table from {pdf_path.name} (page {i + 1}):\n{md}",
                            "source": pdf_path.name,
                            "page": i + 1,
                        })
    return table_chunks

# 4. Load pages and build combined text + table chunks
def load_pdfs(folder="data"):
    pages = []
    for pdf in Path(folder).glob("*.pdf"):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if len(text) > 50:
                pages.append({"source": pdf.name, "page": i + 1, "text": text})
    return pages

def build_chunks(pages, size=800, overlap=120, folder="data"):
    out = []
    for p in pages:
        for j, c in enumerate(chunk_text(p["text"], size, overlap)):
            out.append({
                "id": f"{p['source']}-p{p['page']}-c{j}",
                "text": c,
                "source": p["source"],
                "page": p["page"],
            })
    out.extend(extract_tables(folder))
    return out

# 5. Embed and store in ChromaDB
EMB_NAME = "BAAI/bge-small-en-v1.5"
embedder = SentenceTransformer(EMB_NAME)
client = chromadb.PersistentClient(path="chroma_db")

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()

def source_exists(file_hash, collection="docs"):
    col = client.get_or_create_collection(collection)
    existing = col.get(where={"file_hash": file_hash}, limit=1)
    return len(existing["ids"]) > 0


def index_chunks(chunks, collection="docs"):
    col = client.get_or_create_collection(
        collection, metadata={"hnsw:space": "cosine"}
    )
    for i in range(0, len(chunks), 256):
        batch = chunks[i:i + 256]
        vecs = embedder.encode(
            [c["text"] for c in batch], normalize_embeddings=True
        ).tolist()
        col.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=vecs,
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )
    return col

if __name__ == "__main__":
    pages = load_pdfs()
    # Default: size=800 with 15% overlap (120 chars).
    # For Phase 6 experiments, also test (400, 60) and (1200, 180).
    chunks = build_chunks(pages, size=800, overlap=120)
    print(f"{len(pages)} pages -> {len(chunks)} total chunks (including Markdown tables)")
    index_chunks(chunks)
    print("Indexing complete! Saved to chroma_db/")