
def create_chunks(
    transcript_segments: list,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list:
    """
    Convert timestamped transcript segments into overlapping chunks.

    Each chunk contains:
    - chunk_id
    - text
    - start_time
    - end_time
    """

    if not transcript_segments:
        raise ValueError("Transcript is empty.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and smaller than chunk_size."
        )

    chunks = []
    total_segments = len(transcript_segments)
    start_index = 0

    while start_index < total_segments:

        current_segments = []
        current_length = 0
        end_index = start_index

        # Collect segments until chunk size is reached
        while end_index < total_segments:

            segment = transcript_segments[end_index]
            text = segment["text"].strip()

            if not text:
                end_index += 1
                continue

            extra_length = len(text) + (
                1 if current_segments else 0
            )

            if current_segments and current_length + extra_length > chunk_size:
                break

            current_segments.append(segment)
            current_length += extra_length
            end_index += 1

            if current_length >= chunk_size:
                break

        if not current_segments:
            break

        chunk_text = " ".join(
            segment["text"].strip()
            for segment in current_segments
        )

        first_segment = current_segments[0]
        last_segment = current_segments[-1]

        chunks.append({
            "chunk_id": len(chunks),
            "text": chunk_text,
            "start_time": float(first_segment["start"]),
            "end_time": float(
                last_segment["start"] + last_segment["duration"]
            )
        })

        # Stop when all transcript segments have been processed
        if end_index >= total_segments:
            break

        # Find the next starting segment using approximate
        # character-based overlap
        next_start = end_index
        overlap_length = 0

        while next_start > start_index and overlap_length < chunk_overlap:
            next_start -= 1
            overlap_length += len(
                transcript_segments[next_start]["text"].strip()
            ) + 1

        # Guarantee forward progress
        start_index = max(start_index + 1, next_start)

    return chunks
