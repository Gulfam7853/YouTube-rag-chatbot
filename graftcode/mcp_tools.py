from backend.youtube_loader import (
    extract_video_id,
    fetch_transcript
)

from backend.text_processor import create_chunks
from backend.vector_store import index_video
from backend.rag_chain import ask_question
from backend.video_analyzer import analyze_video
from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_video(url: str) -> dict:
    """Extract transcript and index a YouTube video."""

    video_id = extract_video_id(url)

    transcript_data = fetch_transcript(video_id)
    segments = transcript_data["transcript"]

    chunks = create_chunks(
        transcript_segments=segments,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    index_video(
        video_id,
        chunks
    )

    return {
        "video_id": video_id,
        "language": transcript_data["language"],
        "chunks_created": len(chunks),
        "status": "success"
    }


def chat_with_video(
    video_id: str,
    question: str
) -> dict:
    """Ask questions about an indexed YouTube video."""

    answer = ask_question(
        video_id,
        question
    )

    return {
        "video_id": video_id,
        "question": question,
        "answer": answer
    }


def summarize_video(video_id: str) -> dict:
    """Generate a video summary."""

    summary = analyze_video(
        video_id,
        "summary"
    )

    return {
        "video_id": video_id,
        "summary": summary
    }


def generate_video_mcqs(
    video_id: str,
    count: int = 5
) -> dict:
    """Generate MCQs from a YouTube video."""

    result = analyze_video(
        video_id,
        "mcq",
        count
    )

    return {
        "video_id": video_id,
        "mcqs": result
    }
