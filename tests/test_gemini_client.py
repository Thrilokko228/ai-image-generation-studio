"""Tests for GeminiClientService using mock Google Gen AI SDK responses."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from services.gemini_client import GeminiAPIError, GeminiClientService


class _FakeModelsAPI:
    def __init__(self, *, mode: str = "gemini_image") -> None:
        self.mode = mode
        self.calls: list[dict] = []

    def list(self):
        return [
            SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"]),
            SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
            SimpleNamespace(name="models/imagen-3.0-generate-002", supported_actions=["predict"]),
        ]

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.mode == "error":
            raise RuntimeError("Quota exceeded (429)")
        if self.mode == "text_only":
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(parts=[SimpleNamespace(text="Cannot generate.", inline_data=None)])
                    )
                ]
            )
        if self.mode == "enhance_json":
            return SimpleNamespace(
                text='```json\n{"enhanced_prompt": "A golden-hour lighthouse", "visual_details": "weathered stone", "composition_and_lighting": "rule of thirds", "camera_and_environment": "35mm lens, stormy sea", "preserved_subject_note": "Subject preserved"}\n```',
                candidates=[],
            )
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x89PNG\r\n\x1a\nfakepng"))]
                    )
                )
            ]
        )

    def generate_images(self, **kwargs):
        self.calls.append(kwargs)
        if self.mode == "error":
            raise RuntimeError("Imagen backend failure")
        return SimpleNamespace(
            generated_images=[
                SimpleNamespace(image=SimpleNamespace(image_bytes=b"\x89PNG\r\n\x1a\nimagen"))
            ]
        )


class _FakeTypes:
    class ImageConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class GenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class GenerateImagesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs


def _patch_client(monkeypatch: pytest.MonkeyPatch, svc: GeminiClientService, mode: str = "gemini_image") -> _FakeModelsAPI:
    fake_models = _FakeModelsAPI(mode=mode)
    fake_client = SimpleNamespace(models=fake_models)
    monkeypatch.setattr(svc, "_create_client", lambda: (fake_client, _FakeTypes))
    return fake_models


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    svc = GeminiClientService(api_key="")
    with pytest.raises(GeminiAPIError, match="GEMINI_API_KEY"):
        svc._get_api_key()


def test_connection_and_model_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    _patch_client(monkeypatch, svc)
    res = svc.test_connection()
    assert res["connected"] is True
    assert "gemini-2.5-flash-image" in res["image_models"]
    assert "imagen-3.0-generate-002" in res["image_models"]
    assert "gemini-2.5-flash" in res["text_models"]


def test_generate_images_gemini_and_imagen(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    fake_models = _patch_client(monkeypatch, svc, mode="gemini_image")

    out = svc.generate_images(
        prompt="A cyberpunk fox",
        model_name="gemini-2.5-flash-image",
        aspect_ratio="16:9",
        num_variations=2,
    )
    assert len(out["images"]) == 2
    assert len(fake_models.calls) == 2

    out_img = svc.generate_images(
        prompt="A serene lake",
        model_name="imagen-3.0-generate-002",
        aspect_ratio="4:3",
        num_variations=1,
    )
    assert len(out_img["images"]) == 1


def test_generate_images_error_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    _patch_client(monkeypatch, svc, mode="text_only")

    with pytest.raises(GeminiAPIError, match="Prompt cannot be empty"):
        svc.generate_images(prompt="   ", model_name="gemini-2.5-flash-image")

    with pytest.raises(GeminiAPIError, match="Unsupported aspect ratio"):
        svc.generate_images(prompt="Cat", model_name="gemini-2.5-flash-image", aspect_ratio="21:9")

    with pytest.raises(GeminiAPIError, match="Cannot generate"):
        svc.generate_images(prompt="Cat", model_name="gemini-2.5-flash-image")

    _patch_client(monkeypatch, svc, mode="error")
    with pytest.raises(GeminiAPIError, match="Quota exceeded"):
        svc.generate_images(prompt="Cat", model_name="gemini-2.5-flash-image")


def test_enhance_prompt_json_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    _patch_client(monkeypatch, svc, mode="enhance_json")
    res = svc.enhance_prompt(original_prompt="A lighthouse", style_context="Oil Painting")
    assert res["original_prompt"] == "A lighthouse"
    assert res["enhanced_prompt"] == "A golden-hour lighthouse"
    assert "35mm" in res["camera_and_environment"]
