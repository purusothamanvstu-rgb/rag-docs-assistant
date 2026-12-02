import re
import pymupdf as fitz
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# Step 3.1: Load PDFs page by page
def load_pdfs(folder="data"):
    pages = []
    for pdf in Path(folder).glob("*.pdf"):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if len(text) > 50:  # skip empty or title-only pages
                pages.append({"source": pdf.name, "page": i + 1, "text": text})
    return pages

# Step 3.2: Chunk the text
def clean_text(text):
    text = re.sub(r"-\n", "", text)          # fix hyphenated line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse excessive blank lines
    return text.strip()

def chunk_text(text, size=800, overlap=150):
    text = clean_text(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            # Keep tail overlap from previous chunk if paragraph fits
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail}\n\n{para}".strip() if len(tail) + len(para) <= size else para[:size]
    if current:
        chunks.append(current)
    return chunks

def build_chunks(pages, size=800, overlap=150):
    out = []
    for p in pages:
        for j, c in enumerate(chunk_text(p["text"], size, overlap)):
            out.append({
                "id": f"{p['source']}-p{p['page']}-c{j}",
                "text": c,
                "source": p["source"],
                "page": p["page"],
            })
    return out

# Step 3.3: Embed and store in ChromaDB
from dotenv import load_dotenv
load_dotenv()
EMB_NAME = "BAAI/bge-small-en-v1.5"
embedder = SentenceTransformer(EMB_NAME)
client = chromadb.PersistentClient(path="chroma_db")

def index_chunks(chunks, collection="docs"):
    col = client.get_or_create_collection(
        collection, metadata={"hnsw:space": "cosine"}
    )
    for i in range(0, len(chunks), 256):  # batch to save memory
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
    chunks = build_chunks(pages)
    print(len(pages), "pages ->", len(chunks), "chunks")
    index_chunks(chunks)
    print("Indexing complete! Saved to chroma_db/")