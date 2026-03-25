# 🔍 RAG Pipeline — Retrieval-Augmented Generation System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-Enabled-green?style=for-the-badge&logo=chainlink&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=for-the-badge&logo=openai&logoColor=white" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/TF--IDF-Encoder-blueviolet?style=for-the-badge" />
</p>

<p align="center">
  A production-grade, end-to-end Retrieval-Augmented Generation (RAG) pipeline combining TF-IDF encoding, FAISS vector indexing, GPT-4o generation, and automated evaluation — served through a Streamlit UI.
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Pipeline Phases](#-pipeline-phases)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Evaluation Metrics](#-evaluation-metrics)
- [API Reference](#-api-reference)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🧭 Overview

This system implements a fully modular RAG pipeline that ingests structured documents, encodes them using TF-IDF vectorization, indexes them with FAISS for fast approximate nearest-neighbor retrieval, generates answers via GPT-4o through LangChain, and evaluates results using Exact Match and Recall@K metrics — all surfaced through an interactive Streamlit interface.

**Key capabilities:**

- Document ingestion and validation from a structured JSON corpus
- TF-IDF sparse vector encoding with cosine similarity search via FAISS
- Top-K context retrieval feeding into LLM prompts
- Automated evaluation using token-level exact match and recall scoring
- Zero-exception error handling across all pipeline stages
- Clean Streamlit UI for end-to-end interactive querying

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        RAG PIPELINE                                  │
│                                                                       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  ① Encoding  │───▶│ ② Indexing   │───▶│   ③ Retrieval        │  │
│  │  TF-IDF      │    │  FAISS       │    │   Top-K Search       │  │
│  │  Vectorizer  │    │  IndexFlatIP │    │   (cosine sim)       │  │
│  └──────────────┘    └──────────────┘    └──────────┬───────────┘  │
│                                                       │               │
│  ┌──────────────┐    ┌──────────────┐               │               │
│  │ ⑤ Evaluation │◀───│ ④ Generation │◀──────────────┘               │
│  │  Exact Match │    │  GPT-4o via  │                               │
│  │  Recall@K    │    │  LangChain   │                               │
│  └──────────────┘    └──────────────┘                               │
│                                                                       │
│                    ┌────────────────────┐                            │
│                    │   Streamlit UI     │                            │
│                    │      app.py        │                            │
│                    └────────────────────┘                            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Pipeline Phases

### Phase 1 — Encoding (`src/tfidf_encoder.py`)

| Step | Detail |
|---|---|
| **Input** | `data/documents.json` |
| **Validation** | Each document must contain `doc_id` and `content` fields |
| **Method** | `fit_transform` on full corpus via `TfidfVectorizer` |
| **Output** | `np.ndarray` of TF-IDF sparse vectors |

The `TfidfEncoder` class fits the vectorizer on the entire corpus and exposes a `transform` method for single-query encoding at inference time. Documents failing validation are rejected before fitting begins.

---

### Phase 2 — Indexing (`src/faiss_index.py`)

| Step | Detail |
|---|---|
| **Input** | TF-IDF `np.ndarray` from Phase 1 |
| **Normalization** | `faiss.normalize_L2` applied to all vectors |
| **Index Type** | `IndexFlatIP` — inner product (equivalent to cosine similarity after L2 norm) |
| **Output** | FAISS index + `doc_map` (index position → `doc_id`) |

L2 normalization ensures that inner product search is equivalent to cosine similarity, enabling semantically meaningful nearest-neighbor retrieval without a dedicated cosine index.

---

### Phase 3 — Retrieval

| Step | Detail |
|---|---|
| **Input** | User query string |
| **Transform** | `encoder.transform(query)` → TF-IDF vector |
| **Search** | `indexer.search(vector, top_k=3)` |
| **Output** | Top-3 document `contents` + `doc_ids` |
| **Fallback** | Returns structured error if index is empty or no match is found |

---

### Phase 4 — Generation (`src/assistant.py`)

| Step | Detail |
|---|---|
| **Input** | User query + Top-3 retrieved context |
| **Prompt** | Structured prompt concatenating query with context passages |
| **Model** | `ChatOpenAI` with `gpt-4o` via LangChain |
| **Output** | Generated answer string |
| **Error Handling** | Returns `"ERROR"` string on API failure — no exceptions raised |

The assistant constructs a context-grounded prompt and invokes GPT-4o. All errors are caught internally and surfaced as a safe fallback string, ensuring pipeline continuity.

---

### Phase 5 — Evaluation (`src/pipeline_evaluator.py`)

| Metric | Method | Range |
|---|---|---|
| **Exact Match** | Token-level Counter intersection after normalization | `0.0 – 1.0` |
| **Recall@K** | Matched ground-truth docs divided by total ground truths | `0.0 – 1.0` |
| **Similarity** | Cosine similarity matrix between prediction and reference | `0.0 – 1.0` |

**Answer normalization** applies:
- Lowercase conversion
- Stopword removal
- Punctuation stripping

---

## 📁 Project Structure

```
rag-pipeline/
│
├── app.py                        # Streamlit UI entry point
│
├── data/
│   └── documents.json            # Source document corpus
│
├── src/
│   ├── tfidf_encoder.py          # TF-IDF encoding (TfidfEncoder class)
│   ├── faiss_index.py            # FAISS vector indexing (FaissIndexer class)
│   ├── assistant.py              # LangChain + GPT-4o generation (Assistant class)
│   └── pipeline_evaluator.py    # Evaluation metrics (EvaluationMetrics class)
│
├── tests/
│   ├── test_encoder.py
│   ├── test_indexer.py
│   ├── test_assistant.py
│   └── test_evaluator.py
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## ✅ Prerequisites

- Python `3.10` or higher
- An active [OpenAI API key](https://platform.openai.com/account/api-keys) with access to `gpt-4o`
- `pip` package manager

---

## 📦 Installation

**1. Clone the repository**

```bash
git clone https://github.com/your-org/rag-pipeline.git
cd rag-pipeline
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

---

## ⚙️ Configuration

Copy the example environment file and populate your credentials:

```bash
cp .env.example .env
```

`.env` file:

```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```

**Document corpus format** (`data/documents.json`):

```json
[
  {
    "doc_id": "doc_001",
    "content": "Full text content of the document goes here."
  },
  {
    "doc_id": "doc_002",
    "content": "Another document's content."
  }
]
```

Each entry **must** contain both `doc_id` (string) and `content` (non-empty string). Documents failing validation are rejected at startup.

---

## 🚀 Usage

### Run the Streamlit UI

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser. Enter a natural language query to receive a generated answer grounded in your document corpus, along with retrieved source documents and evaluation scores.

---

### Programmatic Usage

```python
from src.tfidf_encoder import TfidfEncoder
from src.faiss_index import FaissIndexer
from src.assistant import Assistant
from src.pipeline_evaluator import EvaluationMetrics
import json

# Load corpus
with open("data/documents.json") as f:
    docs = json.load(f)

# Phase 1: Encode
encoder = TfidfEncoder()
vectors = encoder.fit_transform(docs)

# Phase 2: Index
indexer = FaissIndexer()
indexer.build(vectors, docs)

# Phase 3: Retrieve
query = "What is retrieval-augmented generation?"
query_vector = encoder.transform(query)
results = indexer.search(query_vector, top_k=3)

# Phase 4: Generate
assistant = Assistant()
answer = assistant.generate(query, results)

# Phase 5: Evaluate
metrics = EvaluationMetrics()
em_score = metrics.exact_match(answer, reference="expected answer")
recall = metrics.recall_at_k(results, ground_truth_ids=["doc_001"])

print(f"Answer      : {answer}")
print(f"Exact Match : {em_score:.3f}")
print(f"Recall@K    : {recall:.3f}")
```

---

## 📊 Evaluation Metrics

### Exact Match Score

Token-level overlap between the predicted answer and reference answer after normalization:

```
ExactMatch = |tokens(prediction) ∩ tokens(reference)| / |tokens(reference)|
```

### Recall@K

Proportion of ground-truth documents successfully retrieved in the top-K results:

```
Recall@K = |retrieved ∩ ground_truth| / |ground_truth|
```

### Cosine Similarity

Computed between the TF-IDF vectors of the prediction and reference answer to capture lexical similarity beyond exact token matching.

---

## 🔌 API Reference

### `TfidfEncoder`

| Method | Signature | Description |
|---|---|---|
| `fit_transform` | `(docs: list[dict]) -> np.ndarray` | Fit vectorizer on corpus and return vectors |
| `transform` | `(text: str) -> np.ndarray` | Transform a single string into a TF-IDF vector |
| `validate_docs` | `(docs: list[dict]) -> bool` | Validate `doc_id` and `content` presence |

### `FaissIndexer`

| Method | Signature | Description |
|---|---|---|
| `build` | `(vectors: np.ndarray, docs: list[dict]) -> None` | L2-normalize and build `IndexFlatIP` |
| `search` | `(vector: np.ndarray, top_k: int) -> list[dict]` | Return top-K documents by cosine similarity |

### `Assistant`

| Method | Signature | Description |
|---|---|---|
| `generate` | `(query: str, context: list[dict]) -> str` | Build prompt and invoke GPT-4o via LangChain |

### `EvaluationMetrics`

| Method | Signature | Description |
|---|---|---|
| `normalize_answer` | `(text: str) -> list[str]` | Lowercase, remove stopwords and punctuation |
| `exact_match` | `(pred: str, ref: str) -> float` | Token intersection score `[0.0, 1.0]` |
| `compute_similarity` | `(pred: str, ref: str) -> float` | Cosine similarity between TF-IDF vectors |
| `recall_at_k` | `(retrieved: list, ground_truth: list) -> float` | Recall score `[0.0, 1.0]` |

---

## 🤝 Contributing

Contributions are welcome. Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m "feat: description of your change"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request against `main`

Please ensure all new code includes corresponding unit tests under `tests/` and passes the existing test suite:

```bash
pytest tests/ -v
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">Built with precision · Powered by GPT-4o · Indexed by FAISS</p>
