from langchain_core.output_parsers import StrOutputParser

from backend.vector_store import get_sampled_video_chunks
from backend.rag_chain import format_docs, get_llm
from config import ANALYSIS_K
from prompts.analysis_prompt import (
    SUMMARY_PROMPT,
    MCQ_PROMPT,
    IMPORTANT_QUESTIONS_PROMPT
)

ANALYSIS_PROMPTS = {
    "summary": SUMMARY_PROMPT,
    "mcq": MCQ_PROMPT,
    "questions": IMPORTANT_QUESTIONS_PROMPT
}


def _prepare_analysis_chain(video_id: str, task: str, count: int = 5):
    if task not in ANALYSIS_PROMPTS:
        raise ValueError(f"Unsupported analysis task: {task}")

    docs = get_sampled_video_chunks(video_id, max_chunks=ANALYSIS_K)

    if not docs:
        raise ValueError(f"No indexed transcript found for video {video_id}.")

    context = format_docs(docs, max_chars=1800)
    chain = ANALYSIS_PROMPTS[task] | get_llm() | StrOutputParser()
    return chain, {"context": context, "count": count}


def analyze_video(video_id: str, task: str, count: int = 5) -> str:
    """Run transcript-grounded analysis (summary, mcq, or questions) for a video."""

    chain, payload = _prepare_analysis_chain(video_id, task, count)
    return chain.invoke(payload)


def stream_analyze_video(video_id: str, task: str, count: int = 5):
    """Stream transcript-grounded analysis token-by-token."""

    chain, payload = _prepare_analysis_chain(video_id, task, count)
    yield from chain.stream(payload)
