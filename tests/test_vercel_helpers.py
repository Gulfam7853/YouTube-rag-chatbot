import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app import (
    IndexRequest,
    _embed_texts,
    _format_context,
    _validated_video_id,
    index_video,
)


class VercelHelperTests(unittest.TestCase):
    def test_format_context_includes_timestamps(self):
        context = _format_context(
            [
                {
                    "start_time": 1.25,
                    "end_time": 3.5,
                    "content": "Opening point",
                }
            ]
        )

        self.assertEqual(context, "[1.2s - 3.5s] Opening point")

    def test_format_context_obeys_character_limit(self):
        context = _format_context(
            [
                {
                    "start_time": 0,
                    "end_time": 1,
                    "content": "A" * 100,
                }
            ],
            max_chars=20,
        )

        self.assertEqual(len(context), 20)

    def test_format_context_omits_unavailable_timestamps(self):
        context = _format_context(
            [
                {
                    "start_time": -1,
                    "end_time": -1,
                    "content": "Pasted transcript text",
                }
            ]
        )

        self.assertEqual(context, "Pasted transcript text")

    def test_video_id_validation_accepts_youtube_urls(self):
        video_id = _validated_video_id(
            "https://www.youtube.com/watch?v=J5_-l7WIO_w"
        )

        self.assertEqual(video_id, "J5_-l7WIO_w")

    def test_embedding_dimension_mismatch_is_reported(self):
        with patch(
            "app._ollama_post",
            return_value={"embeddings": [[0.0]]},
        ):
            with self.assertRaises(HTTPException) as error:
                _embed_texts(["question"])

        self.assertIn("EMBEDDING_DIMENSION", error.exception.detail)

    def test_index_video_uses_pasted_transcript_without_fetching(self):
        with (
            patch("app.fetch_transcript") as fetch_transcript,
            patch("app._embed_texts", return_value=[[0.0] * 768]),
            patch("app._supabase_request") as supabase_request,
        ):
            result = index_video(
                IndexRequest(
                    url="https://www.youtube.com/watch?v=J5_-l7WIO_w",
                    transcript="A pasted transcript.",
                )
            )

        fetch_transcript.assert_not_called()
        self.assertEqual(result["source"], "pasted")
        inserted_row = supabase_request.call_args_list[0].kwargs["payload"][0]
        self.assertEqual(inserted_row["content"], "A pasted transcript.")
        self.assertEqual(inserted_row["start_time"], -1.0)
        self.assertEqual(inserted_row["end_time"], -1.0)

    def test_fetch_failure_explains_manual_transcript_fallback(self):
        with patch(
            "app.fetch_transcript",
            side_effect=RuntimeError("YouTube blocked the request"),
        ):
            with self.assertRaises(HTTPException) as error:
                index_video(
                    IndexRequest(
                        url="https://www.youtube.com/watch?v=J5_-l7WIO_w"
                    )
                )

        self.assertIn(
            "paste it into the optional transcript field",
            error.exception.detail,
        )


if __name__ == "__main__":
    unittest.main()
