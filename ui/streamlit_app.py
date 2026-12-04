import requests
import streamlit as st

API_ASK = "http://127.0.0.1:8000/ask"
API_UPLOAD = "http://127.0.0.1:8000/upload"

st.set_page_config(page_title="Chat with your Documents", layout="wide")
st.title("Chat with your Documents")

with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    if uploaded_file and st.button("Index PDF"):
        with st.spinner(f"Indexing {uploaded_file.name}..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            resp = requests.post(API_UPLOAD, files=files, timeout=120)
        if not resp.ok:
            st.error(f"Server error ({resp.status_code}): {resp.text}")
        else:
            res = resp.json()
            if res.get("status") == "duplicate":
                st.warning(res["message"])
            else:
                st.success(f"Indexed {res['filename']} ({res['chunks_indexed']} chunks)")

q = st.text_input("Ask a question about the documents")

if st.button("Ask") and q:
    with st.spinner("Searching and thinking..."):
        resp = requests.post(API_ASK, json={"question": q}, timeout=120)
    if not resp.ok:
        st.error(f"Server error ({resp.status_code}): {resp.text}")
    else:
        r = resp.json()
        st.subheader("Answer")
        st.write(r["answer"])
        st.caption(f"Latency: {r['latency_s']} s | Chunks used: {len(r['sources'])}")
        st.subheader("Sources")
        for i, s in enumerate(r["sources"], 1):
            with st.expander(f"[{i}] {s['source']} - page {s['page']} (score: {s['rerank_score']:.2f})"):
                st.write(s["text"])