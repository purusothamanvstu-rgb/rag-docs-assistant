import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.retrieve import retrieve_reranked

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

SYSTEM = (
    "You answer questions using ONLY the provided context. "
    "Cite sources inline like [1], [2] matching the numbered context blocks. "
    "If the context is only partly relevant, answer what you can and state what is missing. "
    "If the answer is not in the context at all, say: 'I could not find this in the documents.'"
)

def answer(question, k=5, min_score=-4.0):
    ctx = retrieve_reranked(question, k_final=k, k_candidates=20)
    if not ctx or ctx[0]["rerank_score"] < min_score:
        return {"answer": "I could not find this in the documents.", "sources": []}

    context = "\n\n".join(
        f"[{i+1}] ({c['source']}, p.{c['page']})\n{c['text']}"
        for i, c in enumerate(ctx)
    )
    resp = client.models.generate_content(
        model=MODEL,
        contents=f"Context:\n{context}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0,
        ),
    )
    return {"answer": resp.text, "sources": ctx}

if __name__ == "__main__":
    out = answer(input("Ask: "))
    print("\n" + out["answer"] + "\n")
    print("Sources:")
    for s in out["sources"]:
        print(f"- {s['source']} p. {s['page']} (score: {s['rerank_score']:.2f})")