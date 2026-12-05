import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_API_KEY = os.getenv(
    "OLLAMA_API_KEY",
    ""
)

LLM_MODEL = os.getenv(
    "OLLAMA_LLM_MODEL",
    "qwen2.5:1.5b"
)

EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL",
    "nomic-embed-text:latest"
)

CHROMA_DIRECTORY = "./chroma_db"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
RETRIEVAL_K = 3
ANALYSIS_K = 4

OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "400"))
