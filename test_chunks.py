import sys
from backend.youtube_loader import fetch_transcript
from backend.text_processor import create_chunks

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

VIDEO_URL = "https://www.youtube.com/watch?v=J5_-l7WIO_w"

# Step 1: Fetch transcript
result = fetch_transcript(VIDEO_URL)

transcript = result["transcript"]

print("Total transcript segments:", len(transcript))

# Step 2: Create chunks
chunks = create_chunks(
    transcript_segments=transcript,
    chunk_size=1000,
    chunk_overlap=200
)

print("Total chunks:", len(chunks))

# Step 3: Display first 3 chunks
for chunk in chunks[:3]:

    print("\n" + "=" * 60)

    print("CHUNK ID:", chunk["chunk_id"])
    print("START:", chunk["start_time"])
    print("END:", chunk["end_time"])
    print("TEXT LENGTH:", len(chunk["text"]))

    print("\nCONTENT:")
    print(chunk["text"][:300])
