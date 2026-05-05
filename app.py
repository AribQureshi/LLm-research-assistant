import streamlit as st
import os
import subprocess
from qa_engine import retrieve_context, ask_llm, load_vector_store

def load_qa_engine():
    from qa_engine import retrieve_context, ask_llm, load_vector_store
    return retrieve_context, ask_llm, load_vector_store

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📘",
    layout="wide"
)

# ---------- Session State ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "index_ready" not in st.session_state:
    st.session_state.index_ready = False

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None


# ---------- Title ----------
st.title("📘 AI Research Paper Assistant")
st.caption("RAG-based system using FAISS + LLaMA 3 (Ollama)")


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Controls")

    uploaded_file = st.file_uploader("📄 Upload PDF", type=["pdf"])
    top_k = st.slider("🔎 Context chunks (top-k)", 3, 10, 7)

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []


# ---------- Handle PDF Upload ----------
DATA_DIR = "data"

if uploaded_file:
    os.makedirs(DATA_DIR, exist_ok=True)
    pdf_path = os.path.join(DATA_DIR, uploaded_file.name)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("📚 Indexing document..."):
        subprocess.run(["python3", "ingest.py"], check=True)

    # ✅ Load FAISS ONCE after ingest
    with st.spinner("🔎 Loading vector store..."):
        index, chunks = load_vector_store()
        st.session_state.faiss_index = index
        st.session_state.chunks = chunks
        st.session_state.index_ready = True

    st.success("✅ Document processed successfully!")


# ---------- Load Existing Vector Store ONCE ----------
if (
    not st.session_state.index_ready
    and os.path.exists("vector_store")
):
    with st.spinner("🔎 Loading existing index..."):
        index, chunks = load_vector_store()
        st.session_state.faiss_index = index
        st.session_state.chunks = chunks
        st.session_state.index_ready = True


# ---------- Chat UI ----------
st.subheader("💬 Ask Questions")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ---------- Chat Input ----------
if prompt := st.chat_input("Ask something about the paper..."):
    if not st.session_state.index_ready:
        st.warning("Please upload a PDF first.")
    else:
        # User message
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                context = retrieve_context(
                    prompt,
                    st.session_state.faiss_index,
                    st.session_state.chunks,
                    top_k=top_k
                )
                answer = ask_llm(prompt, context)

                st.markdown(answer)

                with st.expander("📌 Context used by model"):
                    st.write(context)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )