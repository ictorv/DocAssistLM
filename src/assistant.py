from typing import List
from langchain_openai import ChatOpenAI

class assistant:
    """
    An assistant that uses a language model to answer user questions
    based on provided contextual documents.

    Attributes:
        model (str): The name of the LLM model to use (e.g., "gpt-4o").
        llm (ChatOpenAI): An instance of the language model from LangChain.

    """

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.2):
        """
        Initializes the assistant with a specified model and temperature.

        Args:
            model (str): The model name to be used (default is "gpt-4o").
            temperature (float): Controls randomness in the response (0.0–1.0).
        """
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature
        )

    def generate_answer(self, query: str, documents: List[str]) -> str:
        """
        Generates an answer based on a user's query and contextual documents.

        Args:
            query (str): The user's question.
            documents (List[str]): Contextual text used for grounding the answer.

        Returns:
            str: The language model's response. Returns a fallback error message string
                 if the LLM invocation fails (does NOT raise an exception).
        """
        context = "\n".join(documents)
        prompt = (
            "You are an assistant to find similarity in Infrastructure documents. Use only the provided context to answer the question.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )
        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"[ERROR] Failed to generate answer: {e}"
