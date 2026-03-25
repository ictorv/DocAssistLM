from typing import List, Tuple, Union
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import fitz

class tfidfEncoder:
    """
   Encodes text documents into dense vector representations using scikit-learn's TfidfVectorizer (default settings).
   Useful for text similarity search and document indexing.
   """

    def __init__(self):
        """
        Initializes the TF-IDF vectorizer.
        """
        self.vectorizer = TfidfVectorizer()
        self.fitted = False

    def validate_docs(self, documents):
        """
        Validates that each item in the input list is a dictionary containing
        both 'doc_id' and 'content' keys.

        Args:
            documents (List[dict]): A list of dictionaries where each dictionary
                represents a document with:
                    - 'doc_id' (str): Unique identifier for the document.
                    - 'content' (str): Raw text content of the document.

        Raises:
            ValueError: If `documents` is not a list or any item is not a dictionary.
            KeyError: If any dictionary is missing required keys ('doc_id' or 'content').
        """
        if not isinstance(documents, list):
            raise ValueError("documents is not list")
        for itm in documents:
            if not isinstance(itm, dict):
                raise ValueError("Each document must be a dict")
            if "doc_id" not in itm:
                raise KeyError("'doc_id' not available")
            if "content" not in itm:
                raise KeyError("'content' not available")
            

    def fit_transform(self, documents: List[dict]) -> Tuple[List[str], np.ndarray]:
        """
        Fits the TF-IDF vectorizer on the input documents and returns their vectorized representation.

        This method first validates the input, fits the vectorizer to the document contents,
        and then transforms the contents into dense TF-IDF vectors.

        Args:
            documents (List[dict(doc_id, content)]): A list of dictionaries where each dictionary has doc_id and content.

        Returns:
            Tuple[List[str], np.ndarray]:
                - List of document IDs in the same order as the input.
                - 2D NumPy array (shape: [num_docs, num_features]) of TF-IDF feature vectors.

        Raises:
            ValueError: If input format is invalid (delegated to `validate_docs`).
            KeyError: If required keys are missing in any document.

         Note:
            The input `documents` must be validated using `validate_docs` prior to calling fit_transform method.
        """
        self.validate_docs(documents)
        doc_ids = []
        contents = []

        for doc in documents:
            doc_ids.append(doc["doc_id"])
            contents.append(doc["content"])

        vectors = self.vectorizer.fit_transform(contents).toarray()
        self.fitted = True
        return doc_ids, vectors

    def transform(self, documents: List[str]) -> np.ndarray:
        """
        Transforms a list of raw text documents into TF-IDF vectors using the already-fitted vectorizer.

        Args:
            documents (List[str]): A list of raw text strings to transform.

        Returns:
            np.ndarray: 2D NumPy array of TF-IDF vectors (shape: [num_docs, num_features]).

        Raises:
            ValueError: If the vectorizer has not been fitted yet by calling `fit_transform()`.
            TypeError: If `documents` is not a list of strings.
        """
        if not self.fitted:
            raise ValueError("vectorizer not fitted. Call fit_transform()")
        return self.vectorizer.transform(documents).toarray()