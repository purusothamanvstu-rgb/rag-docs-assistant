from sentence_transformers import CrossEncoder
from app.ingest import embedder, client

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def retrieve(question, k=5, collection="docs"):
    col = client.get_collection(collection)
    q = embedder.encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q, n_results=k)
    return [
        {"text": d, "source": m["source"], "page": m["page"]}
        for d, m in zip(res["documents"][0], res["metadatas"][0])
    ]

def retrieve_reranked(question, k_final=5, k_candidates=20):
    cands = retrieve(question, k=k_candidates)
    scores = reranker.predict([(question, c["text"]) for c in cands])
    ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
    return [
        {**c, "rerank_score": float(score)}
        for score, c in ranked[:k_final]
    ]