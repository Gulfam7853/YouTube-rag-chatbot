import os
import textwrap
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.text_processor import create_chunks
from backend.youtube_loader import extract_video_id, fetch_transcript
from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    OLLAMA_API_KEY,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
)


ROOT = Path(__file__).resolve().parent
OLLAMA_TIMEOUT = (10, 90)
SUPABASE_TIMEOUT = (10, 30)
EMBEDDING_BATCH_SIZE = 32
INSERT_BATCH_SIZE = 50
MAX_VIDEO_CHUNKS = 500
MAX_TRANSCRIPT_CHARACTERS = 300_000
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))

app = FastAPI(title="YouTube AI Assistant")


class IndexRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    transcript: str | None = Field(
        default=None,
        max_length=MAX_TRANSCRIPT_CHARACTERS,
    )


class ChatRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    question: str = Field(min_length=1, max_length=2000)


class AnalysisRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    task: Literal["summary", "questions", "mcq"]
    count: int = Field(default=5, ge=1, le=10)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


def _validated_video_id(value: str) -> str:
    try:
        return extract_video_id(value)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _manual_transcript_segments(text: str) -> list[dict]:
    normalized_text = " ".join(text.split())
    if not normalized_text:
        raise ValueError("Pasted transcript must not be empty.")

    return [
        {"text": segment, "start": -1.0, "duration": 0.0}
        for segment in textwrap.wrap(normalized_text, width=200)
    ]


def _ollama_post(endpoint: str, payload: dict) -> dict:
    base_url = OLLAMA_BASE_URL.rstrip("/")
    hostname = (urlsplit(base_url).hostname or "").lower()
    if os.getenv("VERCEL") == "1" and hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        raise HTTPException(
            status_code=503,
            detail="Set OLLAMA_BASE_URL to an Ollama endpoint reachable from Vercel; localhost is not accessible there.",
        )

    headers = {"Content-Type": "application/json"}
    if OLLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {OLLAMA_API_KEY}"

    try:
        response = requests.post(
            f"{base_url}/api/{endpoint}",
            json=payload,
            headers=headers,
            timeout=OLLAMA_TIMEOUT,
        )
    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the configured Ollama endpoint: {error}",
        ) from error

    if not response.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned HTTP {response.status_code}: {response.text[:500]}",
        )

    try:
        return response.json()
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an invalid JSON response.",
        ) from error


def _embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = []
    for offset in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[offset : offset + EMBEDDING_BATCH_SIZE]
        result = _ollama_post(
            "embed",
            {"model": EMBEDDING_MODEL, "input": batch},
        )
        embeddings = result.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise HTTPException(
                status_code=502,
                detail="Ollama returned an unexpected embedding response.",
            )
        for embedding in embeddings:
            if (
                not isinstance(embedding, list)
                or len(embedding) != EMBEDDING_DIMENSION
            ):
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "Embedding dimension does not match "
                        f"EMBEDDING_DIMENSION={EMBEDDING_DIMENSION}. "
                        "Update the Vercel setting and Supabase schema to match the model."
                    ),
                )
            vectors.append(embedding)
    return vectors


def _supabase_request(
    method: str,
    resource: str,
    *,
    params: dict | None = None,
    payload: object = None,
):
    base_url = os.getenv("SUPABASE_URL", "").rstrip("/")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if not base_url or not service_key:
        raise HTTPException(
            status_code=503,
            detail="Configure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY for the deployed app.",
        )

    try:
        response = requests.request(
            method,
            f"{base_url}/rest/v1/{resource}",
            headers={
                "apikey": service_key,
                "Authorization": f"Bearer {service_key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            params=params,
            json=payload,
            timeout=SUPABASE_TIMEOUT,
        )
    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach Supabase: {error}",
        ) from error

    if not response.ok:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase returned HTTP {response.status_code}: {response.text[:500]}",
        )

    if not response.content:
        return None
    try:
        return response.json()
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Supabase returned an invalid JSON response.",
        ) from error


def _format_context(chunks: list[dict], max_chars: int = 6000) -> str:
    entries = []
    used = 0
    for chunk in chunks:
        start_time = float(chunk["start_time"])
        end_time = float(chunk["end_time"])
        if start_time < 0 or end_time < 0:
            entry = chunk["content"]
        else:
            entry = (
                f"[{start_time:.1f}s - "
                f"{end_time:.1f}s] {chunk['content']}"
            )
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(entry) > remaining:
            entry = entry[:remaining]
        entries.append(entry)
        used += len(entry) + 2
    return "\n\n".join(entries)


def _chat_completion(system_prompt: str, user_prompt: str) -> str:
    result = _ollama_post(
        "chat",
        {
            "model": LLM_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": 0.2,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": OLLAMA_NUM_PREDICT,
            },
        },
    )
    answer = (result.get("message") or {}).get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an empty chat response.",
        )
    return answer.strip()


@app.post("/api/index")
def index_video(request: IndexRequest):
    using_pasted_transcript = bool(
        request.transcript and request.transcript.strip()
    )
    try:
        video_id = extract_video_id(request.url)
        if using_pasted_transcript:
            transcript = {
                "language": "provided",
                "transcript": _manual_transcript_segments(request.transcript),
            }
        else:
            transcript = fetch_transcript(video_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=422,
            detail=(
                "Automatic transcript retrieval failed. YouTube may block "
                "requests from Vercel. Open the video on YouTube, choose "
                "\"Show transcript\", copy the transcript, paste it into the "
                "optional transcript field, and try again."
            ),
        ) from error

    chunks = create_chunks(
        transcript_segments=transcript["transcript"],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="No transcript chunks were created for this video.",
        )
    if len(chunks) > MAX_VIDEO_CHUNKS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"This video produced {len(chunks)} chunks; "
                f"the current limit is {MAX_VIDEO_CHUNKS}."
            ),
        )

    embeddings = _embed_texts([chunk["text"] for chunk in chunks])
    rows = [
        {
            "id": f"{video_id}_{chunk['chunk_id']}",
            "video_id": video_id,
            "chunk_id": chunk["chunk_id"],
            "content": chunk["text"],
            "start_time": chunk["start_time"],
            "end_time": chunk["end_time"],
            "embedding": embedding,
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]

    for offset in range(0, len(rows), INSERT_BATCH_SIZE):
        _supabase_request(
            "POST",
            "video_chunks",
            params={"on_conflict": "id"},
            payload=rows[offset : offset + INSERT_BATCH_SIZE],
        )

    _supabase_request(
        "DELETE",
        "video_chunks",
        params={
            "video_id": f"eq.{video_id}",
            "chunk_id": f"gte.{len(chunks)}",
        },
    )
    return {
        "video_id": video_id,
        "language": transcript.get("language", "unknown"),
        "source": "pasted" if using_pasted_transcript else "youtube",
        "chunks_created": len(chunks),
        "status": "success",
    }


@app.post("/api/chat")
def chat_with_video(request: ChatRequest):
    video_id = _validated_video_id(request.video_id)
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    query_embedding = _embed_texts([question])[0]
    matches = _supabase_request(
        "POST",
        "rpc/match_video_chunks",
        payload={
            "query_embedding": query_embedding,
            "match_video_id": video_id,
            "match_count": 4,
        },
    )
    if not matches:
        raise HTTPException(
            status_code=404,
            detail="No indexed transcript found for this video. Load the video first.",
        )

    context = _format_context(matches)
    answer = _chat_completion(
        "Answer using only the supplied transcript context. "
        "Include relevant timestamps when the context contains them; do not "
        "invent timestamps. If the context does not "
        "contain the answer, say the transcript does not mention it.",
        f"TRANSCRIPT CONTEXT:\n{context}\n\nQUESTION:\n{question}",
    )
    return {"answer": answer}


@app.post("/api/analyze")
def analyze_video(request: AnalysisRequest):
    video_id = _validated_video_id(request.video_id)
    chunks = _supabase_request(
        "GET",
        "video_chunks",
        params={
            "select": "chunk_id,content,start_time,end_time",
            "video_id": f"eq.{video_id}",
            "order": "chunk_id.asc",
            "limit": "1000",
        },
    )
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No indexed transcript found for this video. Load the video first.",
        )

    max_samples = 4
    if len(chunks) <= max_samples:
        sampled = chunks
    else:
        indices = {
            round(index * (len(chunks) - 1) / (max_samples - 1))
            for index in range(max_samples)
        }
        sampled = [chunks[index] for index in sorted(indices)]

    context = _format_context(sampled, max_chars=6000)
    if request.task == "summary":
        instructions = (
            "Write a concise English summary with Video Purpose, Key Topics "
            "Covered, and Main Takeaways."
        )
    elif request.task == "questions":
        instructions = (
            f"Create {request.count} exam or interview questions in English "
            "with brief answers."
        )
    else:
        instructions = (
            f"Create {request.count} multiple-choice questions in English. "
            "For each, give four options A-D and the correct answer with a "
            "short explanation."
        )

    result = _chat_completion(
        "You are an educational video analyst. Use only facts explicitly "
        "stated in the transcript. Do not invent information or use outside "
        "knowledge.",
        f"{instructions}\n\nTRANSCRIPT:\n{context}",
    )
    return {"analysis": result}
