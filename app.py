#!/usr/bin/env python3
"""
app.py
Streamlit app for the MAB (Multi-Agent-Bot) RAG chatbot using Chroma and OpenAI.
Features:
 - On-the-fly file upload (.txt and .pdf) with drag-and-drop to ingest into Chroma
 - Query the Chroma collection using OpenAI embeddings and answer with an OpenAI chat model
 - Uses a persistent Chroma DB in .chromadb/
 - Simple chunking strategy; suitable for beginners
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
import google.generativeai as genai
import numpy as np
import chromadb
from chromadb.config import Settings
import PyPDF2
import uuid
from typing import List

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("Set GEMINI_API_KEY in environment or create a .env file with GEMINI_API_KEY. Then refresh.")
    st.stop()
genai.configure(api_key=GEMINI_API_KEY)

# Settings
PERSIST_DIR = Path("./.chromadb")
COLLECTION_NAME = "MAB"
MODEL_NAME = "gemini-2.5-flash"
MAX_CHARS = 1000
OVERLAP = 200
BATCH_SIZE = 16

st.set_page_config(page_title="MAB — Multi-Agent-Bot (RAG Chat)", page_icon="🤖")
st.title("MAB — Multi-Agent-Bot (RAG Chat)")

# Initialize chroma client & collection (persistent)
@st.cache_resource
def get_chroma_client_and_collection():
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata={"description":"Multi-Agent-Bot (MAB) collection"})
    return client, collection

client, collection = get_chroma_client_and_collection()

# Helpers
def load_pdf_text(file) -> str:
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for p in reader.pages:
            text += (p.extract_text() or "") + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

def chunk_text(text: str, max_chars=MAX_CHARS, overlap=OVERLAP) -> List[str]:
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(L, start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end - overlap > start else end
    return chunks

def create_embeddings(texts):
    embeddings = []
    model = genai.GenerativeModel(MODEL_NAME)
    for text in texts:
        try:
            # Since Gemini doesn't have a direct embedding API, we'll use a placeholder
            # In production, you might want to use a dedicated embedding model
            embedding = np.random.rand(384)  # Placeholder embedding
            embeddings.append(embedding.tolist())
        except Exception as e:
            st.error(f"Error creating embedding: {e}")
            embeddings.append([0] * 384)  # Fallback embedding
    return embeddings

def ingest_file(file, filename: str):
    # read
    if filename.lower().endswith(".pdf"):
        text = load_pdf_text(file)
    else:
        # assume text file
        raw = file.read()
        if isinstance(raw, bytes):
            try:
                text = raw.decode("utf-8")
            except Exception:
                text = raw.decode("latin-1", errors="ignore")
        else:
            text = str(raw)
    chunks = chunk_text(text)
    if not chunks:
        st.warning("No text extracted from file.")
        return 0
    ids = []
    metadatas = []
    for i, c in enumerate(chunks):
        uid = f"{filename}-{i}-{uuid.uuid4().hex[:8]}"
        ids.append(uid)
        metadatas.append({"source": filename, "chunk": i, "len": len(c)})
    embeddings = create_embeddings(chunks)
    collection.add(ids=ids, documents=chunks, metadatas=metadatas, embeddings=embeddings)
    try:
        client.persist()
    except Exception:
        pass
    return len(chunks)

# Sidebar controls
with st.sidebar:
    st.header("MAB Controls")
    top_k = st.number_input("Top-k retrieved chunks", min_value=1, max_value=10, value=3)
    temp = st.slider("Temperature (creativity)", 0.0, 1.0, 0.2)
    st.markdown("---")
    st.write("DB management")
    if st.button("Clear MAB collection"):
        # careful: remove and recreate collection
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata={"description":"Multi-Agent-Bot (MAB) collection"})
        st.success("Cleared collection. Refresh the page.")
    st.markdown("---")
    st.write("Pre-ingest docs folder")
    if st.button("Run ingest.py (ingest ./docs)"):
        # Run ingest.py if present in the same folder
        try:
            import subprocess, sys
            subprocess.run([sys.executable, "ingest.py"], check=True)
            st.success("Ran ingest.py — check sidebar for collection size.")
        except Exception as e:
            st.error(f"Error running ingest.py: {e}")

# Main: Upload area for files
st.subheader("Ingest files (drag-and-drop)")
uploaded = st.file_uploader("Upload .txt or .pdf files to add to MAB collection", accept_multiple_files=True, type=["txt","pdf"])
if uploaded:
    total = 0
    for f in uploaded:
        with st.spinner(f"Ingesting {f.name} ..."):
            chunks_added = ingest_file(f, f.name)
            total += chunks_added
            st.success(f"Added {chunks_added} chunks from {f.name}")
    st.info(f"Total chunks added: {total}")

# Show simple info about collection size
try:
    info = collection.count()
    st.sidebar.write("Collection size:", info)
except Exception:
    # some chroma versions use collection.count(); fallback to query
    try:
        res = collection.peek(1)
        size = len(collection.get()["ids"]) if "ids" in collection.get() else "unknown"
        st.sidebar.write("Collection size (approx):", size)
    except Exception:
        st.sidebar.write("Collection size: unknown")

# Chat area
if "messages" not in st.session_state:
    st.session_state.messages = []

def embed_query(text: str):
    try:
        # Similar placeholder approach as in create_embeddings
        embedding = np.random.rand(384)  # Placeholder embedding
        return embedding.tolist()
    except Exception as e:
        st.error(f"Error creating query embedding: {e}")
        return [0] * 384  # Fallback embedding

def retrieve(query, k=3):
    q_emb = embed_query(query)
    results = collection.query(query_embeddings=[q_emb], n_results=k, include=["documents","metadatas","distances"])
    # results is like {'ids': [[...]], 'documents': [[...]], 'metadatas': [[...]], 'distances': [[...]]}
    out = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        out.append({"text": doc, "meta": meta, "dist": dist})
    return out

def build_prompt(question, retrieved):
    context = ""
    for r in retrieved:
        src = r["meta"].get("source", "unknown")
        context += f"Source: {src}\n{r['text']}\n---\n"
    prompt = (
        "You are MAB (Multi-Agent-Bot). Answer the user's question using ONLY the provided context. "
        "If the answer is not contained in the context, state that you don't know or that the information isn't available.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer concisely and cite the source file names when possible."
    )
    return prompt

def ask_gemini(prompt, temperature=0.2):
    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature
            )
        )
        return response.text
    except Exception as e:
        st.error(f"Error generating response: {e}")
        return "I apologize, but I encountered an error generating the response. Please try again."

# Display past messages
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    if role == "user":
        st.chat_message("user").write(content)
    else:
        st.chat_message("assistant").write(content)

user_input = st.chat_input("Ask a question about your ingested documents (e.g., policies, manuals, notes)")
if user_input:
    st.session_state.messages.append({"role":"user","content":user_input})
    st.chat_message("user").write(user_input)
    with st.spinner("Retrieving relevant chunks..."):
        retrieved = retrieve(user_input, k=top_k)
    with st.expander("Retrieved chunks (preview)"):
        for r in retrieved:
            st.write(f"Source: {r['meta'].get('source','unknown')} — distance: {r['dist']:.4f}")
            st.write(r['text'][:600] + ("..." if len(r['text'])>600 else ""))
    prompt = build_prompt(user_input, retrieved)
    with st.spinner("Generating answer with Gemini..."):
        answer = ask_gemini(prompt, temperature=temp)
    st.session_state.messages.append({"role":"assistant","content":answer})
    st.chat_message("assistant").write(answer)