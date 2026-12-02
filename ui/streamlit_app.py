import requests
import streamlit as st

API = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="Chat with your Documents", layout="wide")
st.title("Chat with your Documents")

q = st.text_input("Ask a question about the documents")

if st.button("Ask") and q:
    with st.spinner("Searching and thinking..."):
        r = requests.post(API, json={"question": q}, timeout=120).json()
    st.subheader("Answer")
    st.write(r["answer"])
    st.caption(f"Latency: {r['latency_s']} s | Chunks used: {len(r['sources'])}")
    st.subheader("Sources")
    for i, s in enumerate(r["sources"], 1):
        with st.expander(f"[{i}] {s['source']} - page {s['page']} (score: {s['rerank_score']:.2f})"):
            st.write(s["text"])