# 📄 DOC Parser: Grounded PDF Question Answering System

A Python document parsing and retrieval-augmented question answering (RAG) system built with **PyMuPDF**, **SentenceTransformers**, and **Streamlit**.

---

## 🛡️ Core Rules & Guarantee
- **Document-Grounded Answers Only**: Answers are extracted exclusively from the uploaded PDF document.
- **Zero Hallucinations**: If a question cannot be answered from the document, the system explicitly rejects it and tells the user that the information is not present in the document. Outside/prior knowledge is strictly suppressed.
- **Evidence & Attribution**: Every answer includes the source page number, confidence score, exact extracted sentences, and context passages.

---

## 🚀 How to Run

### Option 1: Interactive Streamlit Web UI (Recommended)
Double-click `run_web_app.bat` or run:
```bash
streamlit run app.py
```
*Allows uploading any PDF via drag-and-drop, interactive question answering, threshold adjustment sliders, and downloading `chunks.json` or `output.txt`.*

### Option 2: Terminal / Command-Line Interface (CLI)
Double-click `run_cli.bat` or run:
```bash
# Interactive mode:
python main.py

# Direct question answering:
python main.py sample.pdf "When was the Constituent Assembly formed?"
python main.py sample.pdf "What is the capital of France?"
```

---

## 📂 Project Architecture

```
DOC parser/
├── app.py                      # Root launcher for the Streamlit web app
├── main.py                     # Root launcher for the CLI system
├── requirements.txt            # Project dependencies
├── run_web_app.bat             # 1-click batch launcher for the web application
├── run_cli.bat                 # 1-click batch launcher for the command-line interface
├── things_learned.text         # Notes and concepts learned during development
│
└── 2-pdf extractor/
    ├── doc_parser.py           # Core DocumentParser engine (PyMuPDF + SentenceTransformers)
    ├── app.py                  # Streamlit application implementation
    ├── main.py                 # CLI implementation with interactive loop
    ├── semantic_search.py      # Standalone semantic similarity search demonstration
    ├── sample.pdf              # Default document (Constitution of India)
    ├── output.txt              # Extracted text page-by-page
    └── chunks.json             # Sentence-aware chunked text data
```

---

## 🔍 How the Retrieval Engine Works

1. **Text Extraction**: Uses `PyMuPDF` to read pages and extract full-fidelity text while preserving whitespace and document structure.
2. **Sentence-Aware Overlapping Chunking**: Chunks are constructed out of complete sentences (100 words with 20-word overlap) so sentences are never cut in half mid-clause.
3. **Dense Vector Indexing**: Encodes chunks into dense 384-dimensional vector space using the `all-MiniLM-L6-v2` transformer model.
4. **Strict Similarity Thresholding**:
   - Cosine similarity between query and chunks is evaluated.
   - If `best_similarity < 0.38` (customizable), the query is marked **unanswerable** from the document.
5. **Verbatim Extractive Answer Synthesis**: Within the top-matching chunks, individual sentences are scored to present exact direct quotes with verified page numbers.
