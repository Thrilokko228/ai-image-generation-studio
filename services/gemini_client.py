"""Google Gemini API client wrapper using the official Google Gen AI SDK (`google-genai`).

Supports:
- Image generation via Gemini native image models (`generate_content` with IMAGE modality)
  and dedicated Imagen models (`generate_images`).
- Prompt enhancement via Gemini text models with structured JSON output.
- Live model discovery via `client.models.list()` so users can verify image-capable models.
"""

from __future__ import annotations

import base64
import json
import os
import re
from typing import Any

SUPPORTED_ASPECT_RATIOS: tuple[str, ...] = ("1:1", "16:9", "9:16", "4:3", "3:4")

DEFAULT_IMAGE_MODELS: list[str] = [
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-lite-image",
    "gemini-2.5-flash-image",
    "pollinations-classic",
]

DEFAULT_TEXT_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]


def format_api_error(exc: Exception) -> str:
    """Extract full diagnostic details from Google Gen AI SDK / HTTP exceptions."""
    parts = [f"{type(exc).__name__}: {exc}"]
    for attr in ("status_code", "code", "status", "details", "response_json"):
        val = getattr(exc, attr, None)
        if val is not None:
            parts.append(f"{attr}={val}")
    return " | ".join(parts)


class GeminiAPIError(Exception):
    """Raised when the Gemini API cannot complete a request or is misconfigured."""


def _normalize_model_name(name: str) -> str:
    cleaned = name.strip()
    if cleaned.startswith("models/"):
        return cleaned[len("models/") :]
    return cleaned


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from Gemini response.")
    return data


def _decode_inline_data(raw_data: bytes | str) -> bytes:
    if isinstance(raw_data, (bytes, bytearray)):
        return bytes(raw_data)
    if isinstance(raw_data, str):
        return base64.b64decode(raw_data)
    raise GeminiAPIError("Unsupported inline image payload type returned by Gemini API.")


class GeminiClientService:
    """Encapsulates all Google Gen AI SDK calls server-side."""

    def __init__(self, api_key: str | None = None) -> None:
        self._explicit_api_key = api_key

    def _get_api_key(self) -> str:
        key = (self._explicit_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key or key == "your_gemini_api_key_here":
            raise GeminiAPIError(
                "GEMINI_API_KEY is not configured. Add a valid key to your .env file "
                "or Hugging Face Space Secrets before calling the Gemini API."
            )
        return key

    def _create_client(self) -> tuple[Any, Any]:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiAPIError(
                "The official 'google-genai' package is not installed. Run: pip install google-genai"
            ) from exc

        api_key = self._get_api_key()
        return genai.Client(api_key=api_key), types

    def list_available_models(self) -> dict[str, list[str]]:
        """Query Gemini API for currently available image-capable and text models."""
        client, _ = self._create_client()
        image_models: list[str] = []
        text_models: list[str] = []
        try:
            for model in client.models.list():
                short_name = _normalize_model_name(getattr(model, "name", "") or "")
                if not short_name:
                    continue
                actions = getattr(model, "supported_actions", None) or getattr(
                    model, "supported_generation_methods", None
                ) or []
                actions_lower = {str(a).lower() for a in actions}
                name_lower = short_name.lower()

                if "image" in name_lower or "nano-banana" in name_lower or "imagen" in name_lower or "predict" in actions_lower:
                    image_models.append(short_name)
                elif (
                    "gemini" in name_lower
                    and ("generatecontent" in actions_lower or not actions_lower)
                    and "embedding" not in name_lower
                    and "tts" not in name_lower
                ):
                    text_models.append(short_name)
        except GeminiAPIError:
            raise
        except Exception as exc:
            raise GeminiAPIError(f"Failed to list Gemini models: {format_api_error(exc)}") from exc

        return {
            "image_models": sorted(set(image_models)),
            "text_models": sorted(set(text_models)),
        }

    def test_connection(self) -> dict[str, Any]:
        """Verify API key connectivity and return discovered model counts."""
        models = self.list_available_models()
        return {
            "connected": True,
            "image_models": models["image_models"],
            "text_models": models["text_models"],
            "message": (
                f"Connected successfully. Discovered {len(models['image_models'])} image-capable "
                f"and {len(models['text_models'])} text models."
            ),
        }

    def generate_images(
        self,
        *,
        prompt: str,
        model_name: str,
        aspect_ratio: str = "1:1",
        num_variations: int = 1,
    ) -> dict[str, Any]:
        """Generate 1..4 images using an image-capable Gemini or Imagen model.

        Never fabricates placeholder images on failure.
        """
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise GeminiAPIError("Prompt cannot be empty.")

        if aspect_ratio not in SUPPORTED_ASPECT_RATIOS:
            raise GeminiAPIError(
                f"Unsupported aspect ratio '{aspect_ratio}'. Allowed: {', '.join(SUPPORTED_ASPECT_RATIOS)}"
            )

        count = max(1, min(4, int(num_variations)))
        model = _normalize_model_name(model_name or os.getenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1"))
        client, types = self._create_client()
        return self._generate_with_gemini_multimodal(client, types, model, cleaned_prompt, aspect_ratio, count)

    def _generate_with_imagen(
        self,
        client: Any,
        types: Any,
        model: str,
        prompt: str,
        aspect_ratio: str,
        count: int,
    ) -> dict[str, Any]:
        try:
            response = client.models.generate_images(
                model=model,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=count,
                    aspect_ratio=aspect_ratio,
                    output_mime_type="image/png",
                ),
            )
        except Exception as exc:
            raise GeminiAPIError(f"Imagen generation failed ({model}): {exc}") from exc

        images_bytes: list[bytes] = []
        for gen_img in getattr(response, "generated_images", []) or []:
            img_obj = getattr(gen_img, "image", None)
            if img_obj is not None:
                raw = getattr(img_obj, "image_bytes", None)
                if raw:
                    images_bytes.append(bytes(raw))

        if not images_bytes:
            raise GeminiAPIError(
                f"Model '{model}' returned no images. Verify model availability and safety filters."
            )

        return {"images": images_bytes, "warnings": [], "model": model}

    def _generate_with_gemini_multimodal(
        self,
        client: Any,
        types: Any,
        model: str,
        prompt: str,
        aspect_ratio: str,
        count: int,
    ) -> dict[str, Any]:
        images_bytes: list[bytes] = []
        warnings: list[str] = []
        last_error: str = ""

        for idx in range(count):
            varied_prompt = (
                prompt
                if count == 1
                else f"{prompt} (Variation {idx + 1} of {count}: explore a distinct composition and framing while keeping the exact subject and style.)"
            )
            try:
                image_config = None
                if hasattr(types, "ImageConfig"):
                    image_config = types.ImageConfig(aspect_ratio=aspect_ratio)

                config_kwargs: dict[str, Any] = {"response_modalities": ["IMAGE"]}
                if image_config is not None:
                    config_kwargs["image_config"] = image_config

                try:
                    config = types.GenerateContentConfig(**config_kwargs)
                    response = client.models.generate_content(
                        model=model,
                        contents=varied_prompt,
                        config=config,
                    )
                except Exception as cfg_exc:
                    # Fallback if older experimental model rejects image_config field
                    if "image_config" in str(cfg_exc).lower() or "aspect_ratio" in str(cfg_exc).lower():
                        fallback_cfg = types.GenerateContentConfig(response_modalities=["IMAGE"])
                        response = client.models.generate_content(
                            model=model,
                            contents=f"{varied_prompt} Aspect ratio {aspect_ratio}.",
                            config=fallback_cfg,
                        )
                    else:
                        raise

                extracted = self._extract_images_from_generate_content(response)
                if extracted:
                    images_bytes.extend(extracted)
                else:
                    text_note = self._extract_text_from_generate_content(response)
                    msg = text_note or "Model returned a response without image data."
                    last_error = msg
                    warnings.append(f"Variation {idx + 1}: {msg}")
            except GeminiAPIError as exc:
                last_error = str(exc)
                warnings.append(f"Variation {idx + 1}: {exc}")
            except Exception as exc:
                detail = format_api_error(exc)
                last_error = detail
                warnings.append(f"Variation {idx + 1}: {detail}")

        if not images_bytes:
            raise GeminiAPIError(
                f"Image generation failed with model '{model}': {last_error or 'No image data returned.'}"
            )

        return {"images": images_bytes, "warnings": warnings, "model": model}

    @staticmethod
    def _extract_images_from_generate_content(response: Any) -> list[bytes]:
        results: list[bytes] = []
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline is not None and getattr(inline, "data", None):
                    results.append(_decode_inline_data(inline.data))
        return results

    @staticmethod
    def _extract_text_from_generate_content(response: Any) -> str:
        texts: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                txt = getattr(part, "text", None)
                if txt:
                    texts.append(txt.strip())
        return " ".join(texts).strip()

    def enhance_prompt(
        self,
        *,
        original_prompt: str,
        style_context: str = "",
        focus: str = "Balanced",
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Use Gemini text model to enrich a prompt while preserving the user's subject."""
        cleaned = original_prompt.strip()
        if not cleaned:
            raise GeminiAPIError("Please enter a prompt to enhance.")

        model = _normalize_model_name(model_name or os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite"))
        client, types = self._create_client()

        system_instruction = (
            "You are a Senior AI Visual Prompt Engineer. Enhance image generation prompts "
            "by adding concrete visual details, composition and lighting guidance, and camera "
            "or environment descriptions while strictly preserving the user's original subject "
            "and intent. Do not invent contradictory subjects. Return ONLY a valid JSON object "
            "with exact keys: 'enhanced_prompt', 'visual_details', 'composition_and_lighting', "
            "'camera_and_environment', 'preserved_subject_note'."
        )
        user_payload = (
            f"Original prompt: {cleaned}\n"
            f"Selected visual styles: {style_context or 'None specified'}\n"
            f"Enhancement focus: {focus}\n"
            "Produce a vivid, cohesive single-paragraph 'enhanced_prompt' ready for an image generator."
        )

        try:
            response = client.models.generate_content(
                model=model,
                contents=user_payload,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    temperature=0.7,
                ),
            )
            raw_text = getattr(response, "text", None) or self._extract_text_from_generate_content(response)
            if not raw_text:
                raise GeminiAPIError("Gemini returned an empty response during prompt enhancement.")
            parsed = _extract_json_object(raw_text)
        except GeminiAPIError:
            raise
        except Exception as exc:
            raise GeminiAPIError(f"Prompt enhancement failed ({model}): {format_api_error(exc)}") from exc

        enhanced = str(parsed.get("enhanced_prompt", "")).strip()
        if not enhanced:
            raise GeminiAPIError("Gemini response did not contain an 'enhanced_prompt' field.")

        return {
            "original_prompt": cleaned,
            "enhanced_prompt": enhanced,
            "visual_details": str(parsed.get("visual_details", "")).strip(),
            "composition_and_lighting": str(parsed.get("composition_and_lighting", "")).strip(),
            "camera_and_environment": str(parsed.get("camera_and_environment", "")).strip(),
            "preserved_subject_note": str(parsed.get("preserved_subject_note", "")).strip(),
            "model": model,
        }
