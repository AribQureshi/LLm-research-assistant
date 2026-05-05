import os
import pickle
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
VECTOR_DIR = "vector_store"

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def read_pdfs(folder):
    texts = []
    for file in os.listdir(folder):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(folder, file))
            for page in reader.pages:
                if page.extract_text():
                    texts.append(page.extract_text())
    return texts


def chunk_text(text, chunk_size=400, overlap=50):
    chunks = []
    words = text.split()
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


def build_vector_store():
    all_text = []
    for doc in read_pdfs(DATA_DIR):
        all_text.extend(chunk_text(doc))

    embeddings = embedder.encode(all_text, show_progress_bar=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs(VECTOR_DIR, exist_ok=True)
    faiss.write_index(index, f"{VECTOR_DIR}/index.faiss")

    with open(f"{VECTOR_DIR}/chunks.pkl", "wb") as f:
        pickle.dump(all_text, f)

    print("✅ Vector store built successfully!")


if __name__ == "__main__":
    build_vector_store()