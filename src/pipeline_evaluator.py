import re
from typing import List
import string
import collections
from sklearn.metrics.pairwise import cosine_similarity
import spacy
import numpy as np


class evaluationMetrics:
    """
    A class to compute evaluation metrics for Retrieval-Augmented Generation (RAG) systems.
    Includes:
    - Text normalization
    - Exact Match (EM) score
    - Recall@K using cosine similarity
    """

    def __init__(self, encoder, similarity_threshold: float = 0.3):
        """
        Initializes the evaluator with a vector encoder, similarity threshold and spacy load.

        Args:
        encoder: A vectorizer or embedding model with a `.transform()` method
                 to encode text for similarity comparison.
        similarity_threshold (float): Cosine similarity threshold to consider
                 a retrieved chunk as relevant (default = 0.5).
                 
        Notes:
        Loads the spaCy language model `en_core_web_sm` for lemmatization and text normalization.
        """
        self.encoder = encoder
        self.similarity_threshold = similarity_threshold
        self.nlp = spacy.load("en_core_web_sm")

    def normalize_answer(self,answer: str) -> str:
        """
        Preprocesses and normalizes a raw answer string to enable reliable text comparison.
        Normalization steps:
            - Lowercasing
            - Removal of Stopwords
            - Stripping leading/trailing punctuation
            - Collapsing multiple spaces into a single space

        Args:
            answer (str): Raw input answer.

        Returns:
            str: Normalized answer string.

        Note:
            This function is used before spaCy tokenization in word match computations.
        """
        answer = answer.lower()
        doc = self.nlp(answer)
        tokens = []
        for token in doc:
            if token.is_stop:
                continue
            text = token.text.strip(string.punctuation)
            if text:
                tokens.append(text)
        normalized = " ".join(tokens)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        return normalized

    def exact_match(self, predicted_answer: str, ground_truth_answers: List[str]) -> float:
        """
        Compute Exact Match (EM) between a predicted and ground truth answer.
        Calculates the maximum fraction of words in the predicted answer that
        are an exact match to words in any of the ground truth answers.

        Args:
            predicted_answer (str): The model-generated or predicted answer.
            ground_truth_answers (List[str]): List of correct/reference answers.

        Returns:
            float: Exact Match score in the range [0.0, 1.0], where 1.0 indicates a perfect match
                   with at least one reference answer.
        """
        pred_norm = self.normalize_answer(predicted_answer)
        pred_doc = self.nlp(pred_norm)
        pred_tokens = [token.text for token in pred_doc]
        pred_counter = collections.Counter(pred_tokens)
 
        best_score = 0.0
        for gt in ground_truth_answers:
            gt_norm = self.normalize_answer(gt)
            gt_doc = self.nlp(gt_norm)
            gt_tokens = [token.text for token in gt_doc]
            gt_counter = collections.Counter(gt_tokens)
 
            intersection = pred_counter & gt_counter
            matched = sum(intersection.values())
            denom = max(len(pred_tokens), len(gt_tokens))
            if denom == 0:
                score = 0.0
            else:
                score = matched / denom
            best_score = max(best_score, score)
 
        return best_score

    def compute_similarity(self, ground_truths: List[str], retrieved_chunks: List[str]) -> List[float]:
        """
        Computes the maximum cosine similarity for each ground-truth string
        against all retrieved chunks.

        Args:
            ground_truths (List[str]): List of ground truth/reference sentences.
            retrieved_chunks (List[str]): List of retrieved context chunks.

        Returns:
            List[float]: List of similarity scores (range: [0.0, 1.0]), one per ground truth.
        """
        gt_vectors = self.encoder.transform(ground_truths)
        chunk_vectors = self.encoder.transform(retrieved_chunks)
        sim_matrix = cosine_similarity(gt_vectors, chunk_vectors)
        return [float(row.max()) for row in sim_matrix]

    def recall_at_k(self, ground_truths: List[str], retrieved_chunks: List[str], k: int) -> float:
        """
        Computes Recall@k using cosine similarity between ground truth and retrieved chunks.

        Args:
            ground_truths (List[str]): List of reference/target answers.
            retrieved_chunks (List[str]): List of all retrieved chunks (ranked or unranked).
            k (int): Number of top chunks to consider for recall.

        Returns:
            float: Recall@k score in the range [0.0, 1.0], representing the proportion of
                   ground truths matched with relevant retrieved chunks.
        """
        top_k_chunks = retrieved_chunks[:k]
        similarities = self.compute_similarity(ground_truths, top_k_chunks)
        matched = sum(1 for s in similarities if s >= self.similarity_threshold)
        return matched / len(ground_truths)

