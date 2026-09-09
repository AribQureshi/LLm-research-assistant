# 📘 AI Research Paper Assistant

A local **Retrieval-Augmented Generation (RAG)** system that allows users to upload research papers in PDF format and ask natural-language questions about their contents.

The application combines **PDF text extraction, semantic chunking, Sentence Transformer embeddings, FAISS vector similarity search, and LLaMA 3 through Ollama** to generate context-grounded answers through a Streamlit interface.

---

## 🚀 Project Overview

Reading and understanding lengthy research papers can be time-consuming. This project provides an interactive research assistant that retrieves the most relevant portions of an uploaded paper and supplies them as context to a local Large Language Model (LLM).

### Core workflow

```text
PDF Upload
    ↓
PDF Text Extraction
    ↓
Text Chunking
    ↓
Sentence Transformer Embeddings
    ↓
FAISS Vector Index
    ↓
Top-K Semantic Retrieval
    ↓
Retrieved Context
    ↓
LLaMA 3 via Ollama
    ↓
Research-Oriented Answer
```

The system is designed to reduce the need to manually search through long documents while keeping the LLM's response grounded in the retrieved document content.

---

## ✨ Key Features

- 📄 Upload research papers in PDF format
- 🧩 Automatically extract text from PDF pages
- ✂️ Split document text into overlapping chunks
- 🧠 Generate semantic embeddings using `all-MiniLM-L6-v2`
- 🔎 Perform similarity search using FAISS
- 🎚️ Configure the number of retrieved context chunks using Top-K
- 🤖 Generate answers using local **LLaMA 3**
- 🖥️ Interactive Streamlit chat interface
- 📌 Display the context retrieved for each answer
- 💬 Maintain conversation history during a session
- 🧹 Clear chat functionality
- 🔒 Local LLM inference through Ollama without requiring a cloud LLM API

---

## 🏗️ System Architecture

### 1. Document Ingestion

When a PDF is uploaded, the application stores it inside the `data/` directory and executes `ingest.py`.

`ingest.py`:

1. Reads PDF files using PyPDF.
2. Extracts text page by page.
3. Splits the text into chunks of approximately 400 words.
4. Uses a 50-word overlap between consecutive chunks.
5. Generates embeddings using:

```text
all-MiniLM-L6-v2
```

6. Stores the embeddings in a FAISS index.
7. Stores the original text chunks in `chunks.pkl`.

---

### 2. Vector Retrieval

For every user question:

1. The question is converted into an embedding.
2. FAISS searches the vector index.
3. The configured Top-K most relevant chunks are retrieved.
4. The retrieved chunks are combined into a context block.

The default interface uses:

```text
Top-K = 7
```

with a configurable range of 3–10.

---

### 3. LLM Generation

The retrieved context is passed to **LLaMA 3** through the Ollama Python client.

The LLM is instructed to:

- identify the main contribution or key idea,
- summarize contributions implied across multiple sentences,
- interpret survey/list-style papers appropriately,
- answer using the retrieved document context.

Because the model runs locally through Ollama, the application does not depend on an external hosted LLM API.

---

## 🖥️ Application Demo

The following screenshot demonstrates the working RAG pipeline after uploading a research paper and asking questions about it.

![RAG Chat Demo](assets/rag-chat-demo.png)

### Demonstrated functionality

The interface shows:

- successful PDF processing,
- uploaded research paper,
- configurable Top-K retrieval,
- natural-language questions,
- LLaMA-generated answers,
- conversation history,
- expandable **Context used by model** section.

This provides a practical demonstration that the application is not simply a generic chatbot: the question is processed against the indexed document and the retrieved context is exposed to the user.

---

## 🧪 Example Interaction

### Question

```text
What is this paper about?
```

The system retrieves relevant document chunks and generates a research-oriented response.

Another example:

```text
What methodology or approach does the paper use?
```

The assistant analyzes the retrieved context and provides a structured explanation.

The retrieved context can be inspected through:

```text
📌 Context used by model
```

This makes the retrieval stage more transparent and provides a basic form of explainability for the generated answer.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| User Interface | Streamlit |
| Programming Language | Python 3.11 |
| PDF Processing | PyPDF |
| Text Embeddings | Sentence Transformers |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Database / Search | FAISS |
| LLM | LLaMA 3 |
| Local LLM Runtime | Ollama |
| Vector Storage | FAISS + Pickle |
| Environment | Python Virtual Environment |

---

## 📁 Project Structure

```text
llm-research-assistant/
│
├── data/
│   └── *.pdf
│
├── vector_store/
│   ├── index.faiss
│   └── chunks.pkl
│
├── app.py
├── ingest.py
├── qa_engine.py
├── requirements.txt
└── README.md
```

### File Responsibilities

#### `app.py`

Implements the Streamlit user interface, PDF upload workflow, session state, Top-K configuration, retrieval and answer generation.

#### `ingest.py`

Handles document ingestion, PDF text extraction, chunking, embedding generation and FAISS index creation.

#### `qa_engine.py`

Implements:

- embedding model loading,
- FAISS vector-store loading,
- semantic retrieval,
- LLaMA 3 question answering.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd llm-research-assistant
```

### 2. Create a Python 3.11 virtual environment

Python 3.11 is recommended for compatibility with the ML dependencies.

```bash
python3.11 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 🤖 Ollama Setup

Install Ollama for your operating system and make sure the LLaMA 3 model is available locally.

Verify:

```bash
ollama --version
```

Check installed models:

```bash
ollama list
```

The project expects:

```text
llama3
```

If it is not available, pull the model:

```bash
ollama pull llama3
```

Test the model:

```bash
ollama run llama3
```

---

## ▶️ Run the Application

From the project directory:

```bash
source venv/bin/activate
python -m streamlit run app.py
```

Then open the local Streamlit URL displayed in the terminal, typically:

```text
http://localhost:8501
```

---

## 📄 Using the Application

1. Start the Streamlit application.
2. Upload a research paper in PDF format.
3. Wait for document processing and vector indexing.
4. Select the desired Top-K value.
5. Ask a question about the paper.
6. The system retrieves relevant chunks.
7. LLaMA 3 generates an answer using the retrieved context.
8. Expand **Context used by model** to inspect the evidence supplied to the LLM.

---

## 🔬 RAG Implementation Details

This project implements the standard RAG pipeline:

### Retrieval

```text
Question → Embedding → FAISS Similarity Search → Relevant Chunks
```

### Generation

```text
Question + Retrieved Context → LLaMA 3 → Answer
```

The separation between retrieval and generation is important because it allows the system to use the uploaded document as an external knowledge source instead of relying solely on the LLM's pretrained knowledge.

---

## 🧠 Embedding Model

The project uses:

```text
all-MiniLM-L6-v2
```

from Sentence Transformers.

This model converts both document chunks and user questions into dense vector representations so that semantically related content can be retrieved even when the wording of the question differs from the wording in the paper.

---

## 🔎 FAISS Retrieval

FAISS is used with:

```python
faiss.IndexFlatL2
```

The vector index performs L2-distance similarity search over the generated embeddings.

The system retrieves the Top-K nearest chunks for every user question.

---

## 💡 Why Local LLaMA 3?

Using LLaMA 3 through Ollama provides several advantages:

- No external LLM API key required
- Local inference
- Greater control over document data
- Suitable for privacy-sensitive research workflows
- Easy experimentation with local models

---

## 🎓 M.Tech-Level Technical Contributions

The project demonstrates several concepts relevant to an M.Tech-level AI/ML project:

- Retrieval-Augmented Generation
- Natural Language Processing
- Transformer-based embeddings
- Vector similarity search
- Information retrieval
- Local LLM inference
- Document intelligence
- Semantic search
- Prompt engineering
- Interactive AI application development

A key architectural strength is that the system exposes the retrieved context to the user, making the retrieval stage inspectable rather than treating the LLM as a black box.

---

## ⚠️ Current Limitations

The current implementation has several areas that can be improved:

- PDF extraction is primarily text based.
- Tables, figures and complex layouts may not be represented correctly.
- Retrieval quality depends on the embedding model and chunking strategy.
- `IndexFlatL2` performs brute-force similarity search and may become expensive for very large collections.
- The current system primarily works with the indexed PDF collection rather than a persistent multi-user document database.
- There is no automated retrieval/generation evaluation benchmark yet.
- Answers can still contain LLM-generated interpretations that require verification against the source paper.

These limitations provide clear opportunities for further research and improvement.

---

## 🚀 Future Enhancements

Potential improvements include:

### Advanced Retrieval

- Hybrid BM25 + vector retrieval
- Cross-encoder reranking
- Metadata-aware retrieval
- Maximum Marginal Relevance (MMR)
- Query expansion

### Document Intelligence

- Table extraction
- Figure understanding
- OCR for scanned papers
- Section-aware chunking
- Citation extraction

### LLM Improvements

- LLaMA model selection
- Structured answer generation
- Source citation generation
- Hallucination detection
- Confidence estimation

### Evaluation

Implement quantitative RAG evaluation using metrics such as:

- Precision@K
- Recall@K
- MRR
- Faithfulness
- Answer relevancy
- Context relevancy

This would significantly strengthen the project from an academic evaluation perspective.

---

## 🔐 Privacy Considerations

The application is designed around local processing:

```text
PDF → Local Embeddings → Local FAISS → Local LLaMA 3
```

No cloud LLM API is required by the current implementation.

However, users should still consider local machine security and access controls when processing confidential research material.

---

## 📌 Reproducibility

The main environment dependencies are maintained in:

```text
requirements.txt
```

The project should be run using the Python version and package versions specified by the repository.

For reproducible experiments, future versions should additionally record:

- dataset/document versions,
- embedding model version,
- LLaMA model version,
- retrieval parameters,
- Top-K values,
- evaluation datasets and metrics.

---

## 📜 License

Add an appropriate open-source license before public distribution, such as MIT, Apache-2.0, or another license compatible with the project and its dependencies.

---

## 👨‍💻 Author

**Arib Qureshi**

M.Tech / AI & Machine Learning Project

---

## ⭐ Project Summary

> **AI Research Paper Assistant** is a local Retrieval-Augmented Generation system that transforms research papers into searchable semantic knowledge and uses retrieved evidence to help LLaMA 3 answer questions about the document.

