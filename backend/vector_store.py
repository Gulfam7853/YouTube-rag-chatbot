import re
from functools import lru_cache
from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.embedding_service import get_embedding_model
from config import CHROMA_DIRECTORY, EMBEDDING_MODEL


def _collection_name_for_model(model_name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name).strip("_-")
    name = f"youtube_transcripts_{safe}" if safe else "youtube_transcripts"
    return name[:63].rstrip("_-")


COLLECTION_NAME = _collection_name_for_model(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_vector_store():
    """Return a cached Chroma vector store instance."""

    embeddings = get_embedding_model()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIRECTORY
    )


def store_video_chunks(video_id: str, chunks: list):

    if not chunks:
        raise ValueError("No chunks available to store.")

    vector_store = get_vector_store()

    # Remove previous chunks for this video
    existing = vector_store.get(
        where={"video_id": video_id}
    )

    if existing and existing.get("ids"):
        vector_store.delete(ids=existing["ids"])

    documents = []
    ids = []

    for chunk in chunks:

        document = Document(
            page_content=chunk["text"],
            metadata={
                "video_id": video_id,
                "chunk_id": chunk["chunk_id"],
                "start_time": chunk["start_time"],
                "end_time": chunk["end_time"]
            }
        )

        documents.append(document)
        ids.append(f"{video_id}_{chunk['chunk_id']}")

    # Generate embeddings and save documents
    vector_store.add_documents(
        documents=documents,
        ids=ids
    )

    return {
        "video_id": video_id,
        "total_chunks": len(documents),
        "status": "success"
    }


def index_video(video_id: str, chunks: list):
    """Alias for store_video_chunks to index transcript chunks into ChromaDB."""

    return store_video_chunks(video_id, chunks)


def get_sampled_video_chunks(video_id: str, max_chunks: int = 4) -> list:
    """Return evenly sampled Document chunks across the video in chronological order."""

    vector_store = get_vector_store()
    data = vector_store.get(
        where={"video_id": video_id},
        include=["documents", "metadatas"]
    )

    raw_docs = data.get("documents") or []
    raw_metas = data.get("metadatas") or []

    if not raw_docs:
        return []

    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw_docs, raw_metas)
    ]
    docs.sort(key=lambda d: (d.metadata or {}).get("chunk_id", 0))

    if len(docs) <= max_chunks:
        return docs

    step = (len(docs) - 1) / (max_chunks - 1)
    indices = sorted({round(i * step) for i in range(max_chunks)})
    return [docs[i] for i in indices]


def search_video_chunks(
    video_id: str,
    question: str,
    k: int = 4
):

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query=question,
        k=k,
        filter={"video_id": video_id}
    )

    return results
