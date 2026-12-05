import sys
from backend.youtube_loader import fetch_transcript

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Replace this with your YouTube video URL
VIDEO_URL = "https://www.youtube.com/watch?v=J5_-l7WIO_w"

try:
    result = fetch_transcript(VIDEO_URL)

    print("\nVIDEO ID:", result["video_id"])
    print("LANGUAGE:", result["language"])
    print("TOTAL SEGMENTS:", len(result["transcript"]))

    print("\nFIRST 5 TRANSCRIPT SEGMENTS:\n")

    for segment in result["transcript"][:5]:
        print(
            f"[{segment['start']:.2f}s] "
            f"{segment['text']}"
        )

except Exception as error:
    print("ERROR:", error)
    sys.exit(1)
