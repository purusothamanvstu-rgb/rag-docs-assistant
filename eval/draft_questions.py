import json
import random
import time
from pydantic import BaseModel
from google.genai import types
from app.ingest import client as chroma_client
from app.generate import client as gemini_client, MODEL

class DraftQA(BaseModel):
    question: str
    answer: str

col = chroma_client.get_collection("docs")
data = col.get(include=["documents", "metadatas"])

# Sample 45 chunks across your indexed documents
total = len(data["ids"])
indices = random.sample(range(total), min(45, total))
drafts = []

for idx, i in enumerate(indices, start=14):
    text = data["documents"][i]
    meta = data["metadatas"][i]

    # Skip overly short fragments
    if len(text.strip()) < 120:
        continue

    prompt = (
        "Based ONLY on the document excerpt below, write 1 specific, self-contained technical question "
        "and its short factual answer. Avoid vague references like 'in this excerpt' or 'in Figure 2' "
        "unless you name what the figure or topic is about.\n\n"
        f"Source: {meta['source']} (page {meta['page']})\n"
        f"Excerpt:\n{text}"
    )

    try:
        resp = gemini_client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=DraftQA,
            ),
        )
        qa = json.loads(resp.text)
        drafts.append({
            "id": idx,
            "question": qa["question"],
            "answer": qa["answer"],
            "source": meta["source"],
            "page": meta["page"],
            "answerable": True,
        })
        print(f"[#{idx}] ({meta['source']} p.{meta['page']}) {qa['question']}")
        time.sleep(1.5)  # stay well within free-tier RPM limits
    except Exception as e:
        print(f"Skipped #{idx}: {e}")

with open("eval/draft_questions.json", "w", encoding="utf-8") as f:
    json.dump(drafts, f, indent=2)

print(f"\nSaved {len(drafts)} draft questions to eval/draft_questions.json")