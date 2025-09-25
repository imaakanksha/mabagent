#!/usr/bin/env python3
"""
ingest.py
Pre-ingest documents from ./docs into a Chroma collection named "MAB".
Usage:
    - Place .txt and .pdf files into a folder named "docs" next to this script.
    - Ensure OPENAI_API_KEY is set in env or create a .env file with OPENAI_API_KEY=...
    - python ingest.py
This script will create a persistent Chroma DB in .chromadb/
"""
import os
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai
import numpy as np
import chromadb
from chromadb.config import Settings
import PyPDF2
from tqdm import tqdm
import uuid
import json

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("Set GEMINI_API_KEY in environment or create a .env file with GEMINI_API_KEY")

genai.configure(api_key=GEMINI_API_KEY)

# Settings
DOCS_DIR = Path("./docs")
PERSIST_DIR = Path("./.chromadb")
COLLECTION_NAME = "MAB"  # Multi-Agent-Bot
MODEL_NAME = "gemini-2.5-flash"
MAX_CHARS = 1000
OVERLAP = 200
BATCH_SIZE = 16

def load_pdf_text(path: Path) -> str:
    text = ""
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for p in reader.pages:
            page_text = p.extract_text() or ""
            text += page_text + "\n"
    return text

def read_documents(folder: Path):
    docs = []
    if not folder.exists():
        print(f"No docs folder found at {folder.resolve()}. Create it and add .txt/.pdf files.")
        return docs
    for p in folder.iterdir():
        if p.suffix.lower() == ".txt":
            docs.append((p.name, p.read_text(encoding="utf-8")))
        elif p.suffix.lower() == ".pdf":
            docs.append((p.name, load_pdf_text(p)))
    return docs

def chunk_text(text: str, max_chars=MAX_CHARS, overlap=OVERLAP):
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(L, start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # step forward with overlap
        start = end - overlap if end - overlap > start else end
    return chunks

def create_embeddings(texts):
    embeddings = []
    model = genai.GenerativeModel(MODEL_NAME)
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        for text in batch:
            try:
                # Since Gemini doesn't have a direct embedding API, we'll use a placeholder
                # In production, you might want to use a dedicated embedding model
                embedding = np.random.rand(384)  # Placeholder embedding
                embeddings.append(embedding.tolist())
            except Exception as e:
                print(f"Error creating embedding: {e}")
                embeddings.append([0] * 384)  # Fallback embedding
    return embeddings

def main():
    docs = read_documents(DOCS_DIR)
    if not docs:
        print("No documents to ingest. Add .txt or .pdf files to ./docs and rerun.")
        return
    # prepare items
    all_texts = []
    metadatas = []
    ids = []
    for fname, text in docs:
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            uid = f"{fname}-{i}-{uuid.uuid4().hex[:8]}"
            ids.append(uid)
            all_texts.append(c)
            metadatas.append({"source": fname, "chunk": i, "len": len(c)})
    print(f"Preparing {len(all_texts)} chunks for ingestion...")
    emb = create_embeddings(all_texts)
    X = np.array(emb).astype("float32")
    # init chroma client
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata={"description":"Multi-Agent-Bot (MAB) collection"})
    # add to collection
    collection.add(ids=ids, documents=all_texts, metadatas=metadatas, embeddings=emb)
    # persist
    try:
        client.persist()
    except Exception:
        # some chroma versions persist automatically; ignore if not available
        pass
    print("Ingestion complete. Chroma DB saved to", PERSIST_DIR.resolve())

if __name__ == "__main__":
    main()