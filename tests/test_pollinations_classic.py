from __future__ import annotations

from email.message import Message
from io import BytesIO
from urllib.error import HTTPError
from unittest.mock import patch

import pytest

from services.gemini_client import GeminiAPIError
from services.pollinations_classic import PollinationsClassicClient


def test_classic_provider_returns_image_bytes() -> None:
    headers = Message()
    headers["Content-Type"] = "image/jpeg"

    class FakeResponse(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    fake = FakeResponse(b"fake-jpeg-bytes")
    fake.headers = headers
    with patch("services.pollinations_classic.urlopen", return_value=fake):
        result = PollinationsClassicClient().generate_images(
            prompt="A red fox", aspect_ratio="16:9", num_variations=1
        )
    assert result["images"] == [b"fake-jpeg-bytes"]
    assert result["model"] == "pollinations-classic"
    assert result["warnings"] == []


def test_classic_provider_explains_rate_limit() -> None:
    headers = Message()
    headers["Retry-After"] = "45"
    error = HTTPError("https://example.test", 402, "rate limited", headers, None)
    with patch("services.pollinations_classic.urlopen", side_effect=error):
        with pytest.raises(GeminiAPIError, match="45 seconds"):
            PollinationsClassicClient().generate_images(prompt="A red fox")


def test_classic_provider_rejects_empty_prompt() -> None:
    with pytest.raises(GeminiAPIError, match="text prompt"):
        PollinationsClassicClient().generate_images(prompt="   ")


def test_classic_provider_reports_single_image_limit() -> None:
    headers = Message()
    headers["Content-Type"] = "image/jpeg"

    class FakeResponse(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    fake = FakeResponse(b"jpeg")
    fake.headers = headers
    with patch("services.pollinations_classic.urlopen", return_value=fake):
        result = PollinationsClassicClient().generate_images(
            prompt="A red fox", num_variations=3
        )
    assert len(result["images"]) == 1
    assert "one image" in result["warnings"][0].lower()
