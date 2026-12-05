import re
from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(url: str) -> str:
    """
    Extract YouTube video ID from common YouTube URL formats or raw video ID.
    """

    if not url or not isinstance(url, str):
        raise ValueError("Invalid YouTube URL or video ID.")

    cleaned = url.strip()

    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", cleaned):
        return cleaned

    patterns = [
        r"(?:v=)([a-zA-Z0-9_-]{11})",
        r"(?:youtu\.be/)([a-zA-Z0-9_-]{11})",
        r"(?:youtube\.com/(?:embed|shorts|live)/)([a-zA-Z0-9_-]{11})",
    ]

    for pattern in patterns:
        match = re.search(pattern, cleaned)

        if match:
            return match.group(1)

    raise ValueError("Invalid YouTube URL or video ID.")


def fetch_transcript(url: str, languages=None):
    """
    Fetch YouTube transcript and return timestamped segments.
    """

    if languages is None:
        languages = ["hi", "en"]

    video_id = extract_video_id(url)

    try:
        api = YouTubeTranscriptApi()

        transcript = api.fetch(
            video_id,
            languages=languages
        )

        segments = []

        for item in transcript:
            segments.append({
                "text": item.text.strip(),
                "start": float(item.start),
                "duration": float(item.duration)
            })

        if not segments:
            raise ValueError("Transcript is empty.")

        return {
            "video_id": video_id,
            "language": transcript.language_code,
            "transcript": segments
        }

    except Exception as e:
        raise RuntimeError(
            f"Could not fetch transcript for video {video_id}: {e}"
        ) from e
