from functools import lru_cache
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

from backend.retriever import get_retriever
from config import (
    OLLAMA_BASE_URL,
    OLLAMA_API_KEY,
    LLM_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
)
from prompts.qa_prompt import QA_PROMPT


@lru_cache(maxsize=4)
def get_llm(temperature: float = 0.2, num_predict: int = OLLAMA_NUM_PREDICT) -> ChatOllama:
    """Return a cached, configured ChatOllama instance."""

    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=OLLAMA_NUM_CTX,
        num_predict=num_predict,
        keep_alive="10m",
        client_kwargs={
            "headers": {
                "Authorization": f"Bearer {OLLAMA_API_KEY}"
            }
        } if OLLAMA_API_KEY else {}
    )


def format_docs(docs: list, max_chars: int = 1800) -> str:
    """Format retrieved Document objects with timestamps, bounded by max_chars."""

    if not docs:
        return ""

    formatted = []
    total_len = 0

    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}
        start = metadata.get("start_time")
        end = metadata.get("end_time")
        if start is not None and end is not None:
            entry = f"[{float(start):.1f}s - {float(end):.1f}s] {doc.page_content}"
        else:
            entry = doc.page_content

        if formatted and total_len + len(entry) + 2 > max_chars:
            break

        formatted.append(entry[:max_chars] if not formatted else entry)
        total_len += len(formatted[-1]) + 2

    return "\n\n".join(formatted)


def _prepare_qa_chain(video_id: str, question: str):
    if not video_id or not video_id.strip():
        raise ValueError("video_id must not be empty.")

    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    retriever = get_retriever(video_id)
    docs = retriever.invoke(question)

    if not docs:
        return None, None

    context = format_docs(docs)
    chain = QA_PROMPT | get_llm() | StrOutputParser()
    return chain, {"context": context, "question": question}


def ask_question(video_id: str, question: str) -> str:
    """Retrieve relevant video transcript chunks and answer a question."""

    chain, payload = _prepare_qa_chain(video_id, question)
    if chain is None:
        return "No indexed transcript found for this video. Please load and index the video first."

    return chain.invoke(payload)


def stream_question(video_id: str, question: str):
    """Stream the answer token-by-token for a video question."""

    chain, payload = _prepare_qa_chain(video_id, question)
    if chain is None:
        yield "No indexed transcript found for this video. Please load and index the video first."
        return

    yield from chain.stream(payload)
