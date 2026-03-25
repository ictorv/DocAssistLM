from typing import List, Tuple
import faiss
import numpy as np

class faissIndexer:
    """
    A FAISS-based dense vector indexer for efficient similarity search using cosine similarity.
    This class builds an in-memory FAISS index from document embeddings and provides a method
    to search for the most similar documents given a query vector.
    """

    def __init__(self):
        """
        Initializes the FAISS indexer.
        """
        self.index = None
        self.doc_map = []
        self.doc_id_to_content = {}

    def build_index(self, vectors: np.ndarray, doc_ids: list[str], documents: list[dict]):
        """
        Builds the FAISS index from dense document vectors.

        Raises:
            ValueError: If input arrays have inconsistent lengths.

        Note:
            This method updates the internal `doc_map` attribute, which is later used
            for retrieving document IDs and mapping them to contents during search.
        """
        if len(vectors) != len(doc_ids) or len(vectors) != len(documents):
            raise ValueError("vectors, doc_ids, and documents are not same length")
 
        vectors = np.array(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)
 
        dimension = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectors)
 
        self.doc_map = list(doc_ids)
        self.doc_id_to_content = {doc["doc_id"]: doc["content"] for doc in documents}

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> Tuple[List[str], List[str]]:
        """
        Search the FAISS index using the provided query vector and return results.

        Returns:
            contents: List of document texts
            doc_ids: List of document IDs
            Both lists are in the same order, where contents[i] corresponds to doc_ids[i].

        Raises:
            AttributeError: If index has not been initialized (i.e., empty index).
            ValueError: If doc_map is empty or no matching docs found.
        """
        if self.index is None:
            raise AttributeError("Index has not been built. Call build_index() first.")
        if not self.doc_map:
            raise ValueError("doc_map is empty.")
 
        query_vector = np.array(query_vector, dtype=np.float32)
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        faiss.normalize_L2(query_vector)
 
        _, indices = self.index.search(query_vector, top_k)
 
        doc_ids = []
        contents = []
        for idx in indices[0]:
            if idx == -1:
                continue
            doc_id = self.doc_map[idx]
            doc_ids.append(doc_id)
            contents.append(self.doc_id_to_content[doc_id])
 
        return contents, doc_ids
