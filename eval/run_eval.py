import json
import statistics
import time
from pydantic import BaseModel
from google.genai import types
from app.retrieve import retrieve, retrieve_reranked
from app.generate import answer, client as gemini_client, MODEL

class JudgeResult(BaseModel):
    correct: bool
    faithful: bool

def call_with_retry(fn, retries=5, base_delay=4.0):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                wait = base_delay * (attempt + 1)
                print(f"  [Retry {attempt + 1}/{retries}] {MODEL} busy, waiting {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise
    return None

def evaluate(use_rerank=True, run_llm_eval=True):
    questions = json.load(open("eval/questions.json", encoding="utf-8"))
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    # 1. Retrieval Hit Rate@5
    hits = 0
    ret_latencies = []
    for q in answerable:
        t0 = time.time()
        res = retrieve_reranked(q["question"], k_final=5, k_candidates=20) if use_rerank else retrieve(q["question"], k=5)
        ret_latencies.append(time.time() - t0)
        if any(r["source"] == q["source"] and abs(r["page"] - q["page"]) <= 1 for r in res):
            hits += 1

    hit_rate = hits / len(answerable) if answerable else 0
    print(f"Retrieval Hit Rate@5 ({'Rerank' if use_rerank else 'Vector-only'}): {hit_rate:.1%} ({hits}/{len(answerable)})")
    print(f"Avg Retrieval Latency: {statistics.mean(ret_latencies):.3f}s")

    if not run_llm_eval:
        return

    # 2. End-to-End Correctness, Faithfulness & Latency
    correct_count, faithful_count = 0, 0
    e2e_latencies = []
    failures = []

    for idx, q in enumerate(answerable, 1):
        print(f"[{idx}/{len(answerable)}] Evaluating Q#{q['id']}...")
        t0 = time.time()
        out = call_with_retry(lambda: answer(q["question"], k=5))
        e2e_latencies.append(time.time() - t0)
        if not out:
            continue

        ctx_text = "\n\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(out["sources"]))
        judge_prompt = (
            "Evaluate the model's RAG answer.\n"
            "1. correct: True if the model answer accurately captures the key facts in the Reference Answer.\n"
            "2. faithful: True if EVERY claim in the model answer is supported by the Retrieved Context (no hallucinations).\n\n"
            f"Question: {q['question']}\n"
            f"Reference Answer: {q['answer']}\n"
            f"Model Answer: {out['answer']}\n"
            f"Retrieved Context:\n{ctx_text}"
        )
        judge_resp = call_with_retry(
            lambda: gemini_client.models.generate_content(
                model=MODEL,
                contents=judge_prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=JudgeResult,
                ),
            )
        )
        if judge_resp:
            verdict = json.loads(judge_resp.text)
            if verdict["correct"]:
                correct_count += 1
            else:
                failures.append({
                    "id": q["id"],
                    "question": q["question"],
                    "expected": q["answer"],
                    "got": out["answer"],
                })
            if verdict["faithful"]:
                faithful_count += 1
        time.sleep(3.5)

    # 3. Abstention Accuracy on Unanswerable Questions
    abstained = 0
    for idx, q in enumerate(unanswerable, 1):
        print(f"[Unanswerable {idx}/{len(unanswerable)}] Evaluating Q#{q['id']}...")
        out = call_with_retry(lambda: answer(q["question"], k=5))
        if out and "could not find this in the documents" in out["answer"].lower():
            abstained += 1
        time.sleep(3.5)

    p95 = sorted(e2e_latencies)[int(0.95 * (len(e2e_latencies) - 1))] if e2e_latencies else 0
    print("\n--- Final Phase 6 Metrics ---")
    print(f"Answer Correctness: {correct_count}/{len(answerable)} ({correct_count/len(answerable):.1%})")
    print(f"Faithfulness:       {faithful_count}/{len(answerable)} ({faithful_count/len(answerable):.1%}) | Hallucination Rate: {1 - faithful_count/len(answerable):.1%}")
    print(f"Abstention Acc:     {abstained}/{len(unanswerable)} ({abstained/len(unanswerable):.1%})")
    print(f"E2E Latency:        avg {statistics.mean(e2e_latencies):.2f}s | p95 {p95:.2f}s")

    with open("eval/failures.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)
    print(f"Saved {len(failures)} wrong answers to eval/failures.json")

if __name__ == "__main__":
    print("--- Comparing Vector-Only vs. Reranked Retrieval ---")
    evaluate(use_rerank=False, run_llm_eval=False)
    print("-" * 50)
    evaluate(use_rerank=True, run_llm_eval=True)