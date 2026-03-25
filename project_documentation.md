# Infrastructure Documentation Assistant — RAG Evaluation Pipeline

## Overview

This project builds a **Retrieval-Augmented Generation (RAG)** system designed to help developers
quickly discover and configure cloud infrastructure resources — Terraform modules, Helm charts,
and Infrastructure-as-Code (IaC) patterns — from a large corpus of internal documentation.

The system is evaluated end-to-end using two metrics:

| Metric | Purpose |
|---|---|
| **Recall@3** | Verifies that the correct document appears in the top-3 retrieved results |
| **Exact Match** | Measures how closely the generated answer matches the known ground-truth answer |

---

## Project Structure

```
project-root/
│
├── src/                        # ⚠️ ALL core modules live here — do NOT place them at root
│   ├── __init__.py
│   ├── tfidf_encoder.py        # TF-IDF vectorization of documents
│   ├── faiss_index.py          # FAISS-based vector index & similarity search
│   ├── assistant.py            # LLM-based answer generation
│   └── pipeline_evaluator.py  # Evaluation metrics (Exact Match, Recall@K)
│
├── data/
│   ├── documents.json          # Corpus of infrastructure documents
│   └── evaluation_data.json    # Query/ground-truth pairs for evaluation
│
├── app.py                      # Streamlit UI — orchestrates the full pipeline
├── requirements.txt
└── rag_app.log
```

> ⚠️ **Critical:** `tfidf_encoder`, `faiss_index`, `assistant`, and `pipeline_evaluator` are
> **all contained within the `src/` package only**. They do not exist as standalone files at
> the project root. Always import them as `from src.<module> import <Class>`.

---

## Pipeline Architecture

```
User Query
    │
    ▼
[1. TF-IDF Encoding]     ← src/tfidf_encoder.py
    │  Converts query into a TF-IDF vector
    ▼
[2. FAISS Retrieval]     ← src/faiss_index.py
    │  Finds top-K most similar document vectors (cosine similarity)
    ▼
[3. Answer Generation]   ← src/assistant.py
    │  Sends query + retrieved docs to an LLM (GPT-4o via LangChain)
    ▼
[4. Evaluation]          ← src/pipeline_evaluator.py
    │  Scores the answer with Exact Match and Recall@K
    ▼
Streamlit UI             ← app.py  (imports all four from src/)
```

---

## Module-by-Module Implementation Guide

### 1. `src/tfidf_encoder.py` — TF-IDF Document Encoder

> 📁 File location: `src/tfidf_encoder.py` — **not** at project root.

**Purpose:** Converts raw text documents into numerical TF-IDF feature vectors that can be
stored in a FAISS index and used for similarity search.

#### Class: `tfidfEncoder`

```python
# Correct import — always use the src. prefix
from src.tfidf_encoder import tfidfEncoder
```

#### Methods to Implement

---

##### `validate_docs(documents)`

Validates the structure of the input document list before encoding.

**Input:**
```python
documents = [
    {"doc_id": "doc1", "content": "Binary search runs in O(log n) time."},
    {"doc_id": "doc2", "content": "Quick sort has O(n log n) average complexity."}
]
```

**Validation Rules:**
- `documents` must be a Python `list`
- Every item must be a `dict`
- Every `dict` must contain both `"doc_id"` and `"content"` keys

**Raises:** `ValueError` if not a list or items are not dicts; `KeyError` if keys are missing.

---

##### `fit_transform(documents) → Tuple[List[str], np.ndarray]`

Fits the TF-IDF vectorizer on all document contents and returns their vector representations.
Call `validate_docs()` internally before fitting.

**Returns:**
- `doc_ids`: A list of all document ID strings (preserving input order)
- `vectors`: A 2D NumPy array of shape `(num_docs, num_features)`

**Example:**
```python
encoder = tfidfEncoder()
doc_ids, vectors = encoder.fit_transform(documents)
# doc_ids → ["doc1", "doc2"]
# vectors → np.ndarray of shape (2, vocab_size)
```

---

##### `transform(documents: List[str]) → np.ndarray`

Transforms new raw text strings into TF-IDF vectors **using the already-fitted vectorizer**.
Used at query time to encode user queries.

**Raises:** `ValueError` if `fit_transform()` has not been called yet.

**Example:**
```python
query_vector = encoder.transform(["What is the time complexity of binary search?"])
# Returns: np.ndarray of shape (1, vocab_size)
```

---

### 2. `src/faiss_index.py` — FAISS Vector Index

> 📁 File location: `src/faiss_index.py` — **not** at project root.

**Purpose:** Stores document vectors in a FAISS index and retrieves the most semantically
similar documents for a given query vector using **cosine similarity**.

Uses `faiss.IndexFlatIP` (Inner Product), which computes cosine similarity when vectors
are L2-normalized beforehand.

#### Class: `faissIndexer`

```python
# Correct import — always use the src. prefix
from src.faiss_index import faissIndexer
```

#### Methods to Implement

---

##### `build_index(vectors, doc_ids, documents)`

Builds the FAISS index from TF-IDF vectors. Internally populates:
- `self.index` — the FAISS `IndexFlatIP` object
- `self.doc_map` — ordered list of doc IDs (same order as vectors)
- `self.doc_id_to_content` — dict mapping each `doc_id` → `content` string

**Steps:**
1. Convert `vectors` to `float32`
2. L2-normalize each vector: `faiss.normalize_L2(vectors)`
3. Create index: `faiss.IndexFlatIP(dimension)`
4. Add vectors to index
5. Populate `doc_map` and `doc_id_to_content`

**Raises:** `ValueError` if `vectors`, `doc_ids`, and `documents` have inconsistent lengths.

---

##### `search(query_vector, top_k=5) → Tuple[List[str], List[str]]`

Searches the FAISS index and returns the top-K most similar documents.

**Steps:**
1. Convert `query_vector` to `float32` and L2-normalize it
2. Run `self.index.search(query_vector, top_k)`
3. Map returned indices → `doc_ids` using `self.doc_map`
4. Map `doc_ids` → content strings using `self.doc_id_to_content`

**Returns:**
- `contents`: List of document text strings (ranked by similarity)
- `doc_ids`: Corresponding list of document ID strings

**Raises:** `AttributeError` if index is not yet built; `ValueError` if `doc_map` is empty.

**Example:**
```python
indexer = faissIndexer()
indexer.build_index(vectors, doc_ids, documents)

contents, ids = indexer.search(query_vector, top_k=3)
# contents → ["Binary search is an efficient...", ...]
# ids      → ["doc102", ...]
```

---

### 3. `src/assistant.py` — LLM Answer Generator

> 📁 File location: `src/assistant.py` — **not** at project root.

**Purpose:** Takes the user query and the top-K retrieved document chunks, constructs
a prompt, and calls an LLM (via LangChain's `ChatOpenAI`) to generate a grounded answer.

#### Class: `assistant`

```python
# Correct import — always use the src. prefix
from src.assistant import assistant
```

**Default model:** `gpt-4o` with `temperature=0.2`

#### Method to Implement

---

##### `generate_answer(query, documents) → str`

Constructs a prompt using the retrieved documents as context and invokes the LLM.

**Recommended Prompt Pattern:**
```
You are a helpful assistant. Use only the provided context to answer the question.

Context:
<doc 1 content>
<doc 2 content>
<doc 3 content>

Question: <user query>
Answer:
```

**Returns:** The LLM's response as a plain string.

**Error Handling:** Must **not** raise exceptions. If the LLM call fails (e.g., invalid API key,
network error), return a string like:
```
"[ERROR] Failed to generate answer: <error message>"
```

---

### 4. `src/pipeline_evaluator.py` — Evaluation Metrics

> 📁 File location: `src/pipeline_evaluator.py` — **not** at project root.

**Purpose:** Evaluates RAG pipeline quality by comparing generated answers against
ground-truth references using normalized text comparison and cosine similarity.

#### Class: `evaluationMetrics`

```python
# Correct import — always use the src. prefix
from src.pipeline_evaluator import evaluationMetrics
metrics = evaluationMetrics(encoder, similarity_threshold=0.3)
```

Uses **spaCy** (`en_core_web_sm`) for linguistic normalization.

#### Methods to Implement

---

##### `normalize_answer(answer: str) → str`

Normalizes raw text for reliable comparison. Apply these steps **in order**:

1. **Lowercase** the entire string
2. **Remove stopwords** (use spaCy's default English stopword list)
3. **Strip punctuation** from tokens
4. **Collapse whitespace** — reduce any sequence of spaces to a single space and strip

**Example:**
```python
normalize_answer("The time complexity of Binary Search is O(log n)!")
# → "time complexity binary search o log n"
```

---

##### `exact_match(predicted_answer, ground_truth_answers) → float`

Computes a word-level overlap score between the predicted answer and each ground truth.
Returns the **maximum** score across all ground truths.

**Algorithm:**
1. Normalize both predicted and each ground truth string
2. Tokenize into word lists using spaCy
3. Count word-level matches using `collections.Counter` intersection
4. Score = `sum(matched_counts) / max(len(predicted_tokens), len(gt_tokens))`
5. Return the maximum score across all ground truths

**Returns:** A float in `[0.0, 1.0]`

**Example:**
```python
predicted = "The time complexity of binary search is O(log n)."
ground_truths = ["The time complexity of binary search is O(log n)"]
metrics.exact_match(predicted, ground_truths)
# → 1.0
```

---

##### `compute_similarity(ground_truths, retrieved_chunks) → List[float]`

Computes the **maximum cosine similarity** between each ground truth and all retrieved chunks.

**Algorithm:**
1. Encode all `ground_truths` and all `retrieved_chunks` using `self.encoder.transform()`
2. Compute pairwise cosine similarity matrix using `sklearn.metrics.pairwise.cosine_similarity`
3. For each ground truth row, record the **maximum** similarity score across all chunk columns

**Returns:** A list of floats (one per ground truth), each in `[0.0, 1.0]`

---

##### `recall_at_k(ground_truths, retrieved_chunks, k) → float`

Measures what fraction of ground truths are covered by the top-K retrieved chunks.

**Algorithm:**
1. Take only the first `k` items from `retrieved_chunks`
2. Call `compute_similarity(ground_truths, retrieved_chunks[:k])`
3. Count how many ground truths have a similarity score `≥ self.similarity_threshold`
4. `Recall@K = matched_count / len(ground_truths)`

**Returns:** A float in `[0.0, 1.0]`

**Example:**
```python
recall = metrics.recall_at_k(
    ground_truths=["The time complexity of binary search is O(log n)"],
    retrieved_chunks=["Binary search runs in O(log n)..."],
    k=3
)
# → 1.0
```

---

## End-to-End Example

### Input Documents (`data/documents.json`)
```json
[
  {
    "doc_id": "doc102",
    "content": "Binary search is an efficient algorithm for finding a target value within a sorted array. The time complexity of binary search is O(log n)."
  },
  {
    "doc_id": "doc2",
    "content": "In binary search, the middle element is compared to the target value."
  }
]
```

### Evaluation Sample (`data/evaluation_data.json`)
```json
{
  "query_id": "q1",
  "query": "What is the time complexity of binary search?",
  "relevant_docs_id": ["doc102"],
  "ground_truth": ["The time complexity of binary search is O(log n)"]
}
```

### Expected Output
```
Recall@3:    1.0
Exact Match: 1.0
Answer:      "The time complexity of binary search is O(log n)."
```

---

## Running the Application

### Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Set API Key
```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Launch Streamlit App
```bash
streamlit run app.py
```

---

## Key Implementation Notes

- **All four modules live exclusively in `src/`** — never create or edit them at the project root.
  Always import as `from src.tfidf_encoder import tfidfEncoder`, `from src.faiss_index import faissIndexer`, etc.
- **L2 Normalization is mandatory** before adding vectors to `IndexFlatIP`. Without it,
  inner product does not equal cosine similarity.
- **`fit_transform()` must be called before `transform()`**. The encoder sets
  `self.fitted = True` only after fitting; check this flag in `transform()`.
- **`generate_answer()` must never raise** — catch all exceptions and return an error string.
- **`normalize_answer()` drives both metrics** — ensure stopwords and punctuation are
  removed consistently before any token-level comparison.
- **`similarity_threshold` defaults to `0.3`** in `evaluationMetrics`. A retrieved chunk
  counts as a hit only if its cosine similarity with any ground truth meets this threshold.
