from functools import lru_cache
from langchain_ollama import OllamaEmbeddings

from config import OLLAMA_BASE_URL, EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():
    """Return a cached OllamaEmbeddings instance."""

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
        keep_alive=600
    )
