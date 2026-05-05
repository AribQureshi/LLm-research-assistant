import faiss
import pickle
import streamlit as st
from sentence_transformers import SentenceTransformer
import ollama

VECTOR_DIR = "vector_store"


# ✅ Load embedding model ONLY ONCE (cached)
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ✅ Load FAISS index + chunks once
@st.cache_resource
def load_vector_store():
    index = faiss.read_index(f"{VECTOR_DIR}/index.faiss")
    with open(f"{VECTOR_DIR}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def retrieve_context(question, index, chunks, top_k=7):
    embedder = load_embedder()
    q_embedding = embedder.encode([question])
    _, indices = index.search(q_embedding, top_k)
    return "\n".join([chunks[i] for i in indices[0]])


def ask_llm(question, context):
    prompt = f"""
You are a research paper analysis assistant.

Using the context below:
- Identify the main contribution or key idea of the paper
- If the contribution is implied across multiple sentences, summarize it
- If the document is a survey or list of papers, explain that instead

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]