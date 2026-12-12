"""Free, anonymous Pollinations Classic image-generation client.

The upstream service is free and requires no API key, but is best-effort and
rate-limited per public IP. It currently allows one image request at least
45 seconds apart and returns JPEG images with a small provider logo.
"""

from __future__ import annotations

import secrets
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from services.gemini_client import GeminiAPIError

_ASPECT_DIMENSIONS = {
    "1:1": (768, 768),
    "16:9": (768, 432),
    "9:16": (432, 768),
    "4:3": (768, 576),
    "3:4": (576, 768),
}


class PollinationsClassicClient:
    """Calls the no-key, rate-limited Pollinations Classic image endpoint."""

    endpoint = "https://image.pollinations.ai/prompt/"

    def generate_images(
        self,
        *,
        prompt: str,
        aspect_ratio: str = "1:1",
        num_variations: int = 1,
    ) -> dict:
        cleaned = prompt.strip()
        if not cleaned:
            raise GeminiAPIError("Please enter a text prompt before generating images.")
        if aspect_ratio not in _ASPECT_DIMENSIONS:
            raise GeminiAPIError(
                f"Unsupported aspect ratio '{aspect_ratio}'. Allowed: {', '.join(_ASPECT_DIMENSIONS)}"
            )

        width, height = _ASPECT_DIMENSIONS[aspect_ratio]
        params = urlencode({
            "width": width,
            "height": height,
            "seed": secrets.randbelow(2_000_000_000),
            "safe": "true",
        })
        url = f"{self.endpoint}{quote(cleaned, safe='')}?{params}"
        request = Request(url, headers={"User-Agent": "AI-Image-Generation-Studio/1.0", "Accept": "image/jpeg"})

        try:
            with urlopen(request, timeout=180) as response:
                content_type = response.headers.get("Content-Type", "").lower()
                payload = response.read(20 * 1024 * 1024 + 1)
                if len(payload) > 20 * 1024 * 1024:
                    raise GeminiAPIError("The image provider returned a file larger than the 20 MB safety limit.")
                if not content_type.startswith("image/"):
                    detail = payload[:500].decode("utf-8", errors="replace")
                    raise GeminiAPIError(
                        "Pollinations did not return an image. It may be rate-limited or temporarily unavailable. "
                        f"Provider response: {detail}"
                    )
                if not payload:
                    raise GeminiAPIError("Pollinations returned an empty image response.")
        except HTTPError as exc:
            retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
            if exc.code in (402, 429):
                wait = f" Try again after {retry_after} seconds." if retry_after.isdigit() else ""
                raise GeminiAPIError(
                    "The free Pollinations request limit has been reached for this public IP." + wait
                ) from exc
            raise GeminiAPIError(f"Pollinations image generation failed (HTTP {exc.code}): {exc.reason}") from exc
        except URLError as exc:
            raise GeminiAPIError(f"Could not connect to the free image provider: {exc.reason}") from exc
        except TimeoutError as exc:
            raise GeminiAPIError("The free image provider timed out. Please try again later.") from exc

        warnings = []
        if int(num_variations) > 1:
            warnings.append(
                "Pollinations Classic provides one image per request. One image was generated; "
                "wait at least 45 seconds before requesting another variation."
            )
        return {
            "images": [payload],
            "warnings": warnings,
            "model": "pollinations-classic",
        }
