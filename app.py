import logging
import json
import os
import streamlit as st
from src.tfidf_encoder import tfidfEncoder
from src.faiss_index import faissIndexer
from src.assistant import assistant
from src.pipeline_evaluator import evaluationMetrics
from dotenv import load_dotenv
load_dotenv()  

logging.basicConfig(
    filename="rag_app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

DATA_DIR = "data"
DOC_PATH = os.path.join(DATA_DIR, "documents.json")
EVAL_PATH = os.path.join(DATA_DIR, "evaluation_data.json")


def load_json(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Error loading {filepath}: {e}")
        return []

@st.cache_data(show_spinner="🔄 Loading documents...")
def load_documents():
    with open(DOC_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource(show_spinner="⚙️ Setting up pipeline...")
def setup_pipeline():
    documents = load_documents()
    encoder = tfidfEncoder()
    doc_ids, tfidf_vectors = encoder.fit_transform(documents)

    index = faissIndexer()
    index.build_index(tfidf_vectors, doc_ids, documents)

    rag_assistant = assistant()
    metrics = evaluationMetrics(encoder)


    return encoder, index, rag_assistant, metrics, documents


def run_query(question, ground_truth, ground_truths_ids, index, encoder, rag_assistant, metrics, top_k):
    try:
        query_vector = encoder.transform([question])
        top_k_docs_content, top_k_ids = index.search(query_vector, top_k=top_k)
        answer = rag_assistant.generate_answer(question, top_k_docs_content)
        em_score = metrics.exact_match(answer, ground_truth)
        recall_scores = metrics.recall_at_k(ground_truth, top_k_docs_content, 3)
        return answer, top_k_docs_content, em_score, recall_scores

    except NotImplementedError as e:
        st.warning(f"Please {e} before test")

    except Exception as e:
        st.error("error ", e)
        logging.error(f"Query failed: {e}")
        return "Error generating answer.", [], {}


def main():
    try:
        st.set_page_config(page_title="Developer RAG Assistant", layout="wide")
        st.title("End to End Pipeline Evaluation")
        st.markdown("Test your retrieval-augmented generation pipeline with semantic evaluation.\n")

        with st.expander("📂 View Example Data"):
            st.code(f"Documents: {DOC_PATH}\nEval Samples: {EVAL_PATH}")

        encoder, index, rag_assistant, metrics, documents = setup_pipeline()

        st.markdown("## 🔍 Choose or Ask a Question")
        eval_samples = load_json(EVAL_PATH)
        sample_map = {f"{s['query_id']} - {s['query']}": s for s in eval_samples}
        options = list(sample_map.keys())

        selection = st.selectbox("🔓 Questions", options)
        top_k = st.selectbox("ForTop-3 value for evaluation", [3])

        ground_truths = []
        ground_truths_ids = []

        selected_sample = sample_map[selection]
        question = selected_sample["query"]
        ground_truths = selected_sample["ground_truth"]
        ground_truths_ids = selected_sample["relevant_docs_id"]
        st.markdown(f"**Question:** {question}")
        st.markdown("**Ground Truths:**")
        for gt in ground_truths:
            st.markdown(f"- {gt}")

        if question and st.button("Run RAG"):
            logging.info(f"User query: {question}")

            answer, retrieved_docs, em_score, recall = run_query(
                question, ground_truths, ground_truths_ids, index, encoder, rag_assistant, metrics, top_k=top_k
            )

            st.markdown("### 📄 Retrieved Documents")
            for i, doc in enumerate(retrieved_docs[:3]):
                preview = doc[:200].replace("\n", " ") + "..."
                with st.expander(f"Doc #{i + 1} Preview: {preview}"):
                    st.markdown(doc)

            st.markdown("### 🤖 Assistant Answer")
            with st.expander("View Assistant Answer"):
                st.markdown(answer)

            if ground_truths:
                st.markdown("### 📊 Recall@k Evaluation")
                st.write({"Recall@k": recall})
                st.markdown("### Exact match")
                st.write(em_score)
                logging.info(f"Recall@k: {recall}")
                logging.info(f"Exact match score: {em_score}")
            else:
                st.info("No ground truths provided. Skipping evaluation.")

            logging.info(f"Answer: {answer}")

    except NotImplementedError as e:
        st.warning(f"Please {e} before test")

    except Exception as e:
        st.error(f"❌ An error occurred: {str(e)}")

if __name__ == "__main__":
    main()
