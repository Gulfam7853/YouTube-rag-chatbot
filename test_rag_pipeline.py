import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from backend.youtube_loader import extract_video_id
from backend.vector_store import search_video_chunks
from backend.retriever import get_retriever
from backend.video_analyzer import analyze_video
from graftcode.mcp_tools import (
    load_video,
    chat_with_video,
    summarize_video,
    generate_video_mcqs,
)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def test_extract_video_id():
    assert extract_video_id("https://www.youtube.com/watch?v=J5_-l7WIO_w") == "J5_-l7WIO_w"
    assert extract_video_id("https://youtu.be/J5_-l7WIO_w?t=10") == "J5_-l7WIO_w"
    assert extract_video_id("https://www.youtube.com/embed/J5_-l7WIO_w") == "J5_-l7WIO_w"
    assert extract_video_id("https://www.youtube.com/shorts/J5_-l7WIO_w") == "J5_-l7WIO_w"
    assert extract_video_id("J5_-l7WIO_w") == "J5_-l7WIO_w"
    try:
        extract_video_id("not-a-valid-url")
        raise AssertionError("Expected ValueError for invalid URL")
    except ValueError:
        pass
    log("[PASS] extract_video_id")


def test_end_to_end_pipeline():
    video_url = "https://www.youtube.com/watch?v=J5_-l7WIO_w"
    log("Starting load_video...")
    t0 = time.time()
    load_result = load_video(video_url)
    assert load_result["status"] == "success"
    assert load_result["video_id"] == "J5_-l7WIO_w"
    assert load_result["chunks_created"] > 0
    log(f"[PASS] load_video ({time.time() - t0:.1f}s): {load_result}")

    video_id = load_result["video_id"]

    log("Starting search_video_chunks...")
    results = search_video_chunks(video_id, "What is this video about?", k=2)
    assert len(results) > 0
    for doc, _score in results:
        assert doc.metadata["video_id"] == video_id
    log(f"[PASS] search_video_chunks returned {len(results)} filtered results")

    log("Starting get_retriever...")
    retriever = get_retriever(video_id, k=3)
    docs = retriever.invoke("main topic")
    assert len(docs) > 0
    assert all(d.metadata["video_id"] == video_id for d in docs)
    log(f"[PASS] get_retriever returned {len(docs)} docs")

    log("Starting chat_with_video...")
    t0 = time.time()
    qa_res = chat_with_video(video_id, "What is the main topic explained in this video?")
    assert qa_res["answer"] and len(qa_res["answer"].strip()) > 0
    log(f"[PASS] chat_with_video ({time.time() - t0:.1f}s): {qa_res['answer'][:200].replace(chr(10), ' ')}")

    log("Starting summarize_video...")
    t0 = time.time()
    sum_res = summarize_video(video_id)
    assert sum_res["summary"] and len(sum_res["summary"].strip()) > 0
    log(f"[PASS] summarize_video ({time.time() - t0:.1f}s): {sum_res['summary'][:200].replace(chr(10), ' ')}")

    log("Starting analyze_video(questions)...")
    t0 = time.time()
    q_res = analyze_video(video_id, "questions")
    assert q_res and len(q_res.strip()) > 0
    log(f"[PASS] analyze_video(questions) ({time.time() - t0:.1f}s): {q_res[:200].replace(chr(10), ' ')}")

    log("Starting generate_video_mcqs...")
    t0 = time.time()
    mcq_res = generate_video_mcqs(video_id, count=3)
    assert mcq_res["mcqs"] and len(mcq_res["mcqs"].strip()) > 0
    log(f"[PASS] generate_video_mcqs ({time.time() - t0:.1f}s): {mcq_res['mcqs'][:200].replace(chr(10), ' ')}")


if __name__ == "__main__":
    test_extract_video_id()
    test_end_to_end_pipeline()
    log("ALL TESTS PASSED!")
