from backend.vector_store import get_vector_store
from config import RETRIEVAL_K


def get_retriever(video_id: str, k: int = RETRIEVAL_K):
    """Return a Chroma retriever filtered to the given YouTube video ID."""

    if not video_id or not video_id.strip():
        raise ValueError("video_id must not be empty.")

    vector_store = get_vector_store()

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k,
            "filter": {"video_id": video_id}
        }
    )
