import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app import _embed_texts, _format_context, _validated_video_id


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


if __name__ == "__main__":
    unittest.main()
