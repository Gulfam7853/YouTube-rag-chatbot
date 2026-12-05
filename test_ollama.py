
from langchain_ollama import ChatOllama, OllamaEmbeddings
from config import (
    OLLAMA_BASE_URL,
    LLM_MODEL,
    EMBEDDING_MODEL
)

llm = ChatOllama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2
)

response = llm.invoke("What is Retrieval Augmented Generation?")
print("LLM:", response.content)

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL
)

vector = embeddings.embed_query("YouTube RAG chatbot")
print("Embedding dimensions:", len(vector))
