"""Tests for GeminiClientService using mock Google Gen AI SDK responses."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.gemini_client import (
    DEFAULT_IMAGE_MODELS,
    DEFAULT_TEXT_MODELS,
    GeminiAPIError,
    GeminiClientService,
)


class _FakeModelsAPI:
    def __init__(self, *, mode: str = "gemini_image") -> None:
        self.mode = mode
        self.calls: list[dict] = []

    def list(self):
        return [
            SimpleNamespace(name="models/gemini-nano-banana-2.1", supported_actions=["generateContent"]),
            SimpleNamespace(name="models/gemini-3.1-flash-lite-image", supported_actions=["generateContent"]),
            SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
        ]

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.mode == "error":
            err = RuntimeError("Quota exceeded (429): Image generation requires Paid Tier billing.")
            err.status_code = 429  # type: ignore[attr-defined]
            raise err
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


class _FakeTypes:
    class ImageConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class GenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs


def _patch_client(monkeypatch: pytest.MonkeyPatch, svc: GeminiClientService, mode: str = "gemini_image") -> _FakeModelsAPI:
    fake_models = _FakeModelsAPI(mode=mode)
    fake_client = SimpleNamespace(models=fake_models)
    monkeypatch.setattr(svc, "_create_client", lambda: (fake_client, _FakeTypes))
    return fake_models


def test_default_model_lists() -> None:
    assert DEFAULT_IMAGE_MODELS[0] == "gemini-nano-banana-2.1"
    assert "gemini-3.1-flash-lite-image" in DEFAULT_IMAGE_MODELS
    assert "gemini-2.5-flash-image" in DEFAULT_IMAGE_MODELS
    assert DEFAULT_TEXT_MODELS == ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]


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
    assert "gemini-nano-banana-2.1" in res["image_models"]
    assert "gemini-3.1-flash-lite-image" in res["image_models"]
    assert "gemini-3.5-flash-lite" in res["text_models"]


def test_generate_images_gemini_multimodal(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    fake_models = _patch_client(monkeypatch, svc, mode="gemini_image")

    out = svc.generate_images(
        prompt="A cyberpunk fox",
        model_name="gemini-nano-banana-2.1",
        aspect_ratio="16:9",
        num_variations=2,
    )
    assert len(out["images"]) == 2
    assert len(fake_models.calls) == 2
    assert fake_models.calls[0]["config"].kwargs["response_modalities"] == ["IMAGE"]


def test_generate_images_error_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    _patch_client(monkeypatch, svc, mode="text_only")

    with pytest.raises(GeminiAPIError, match="Prompt cannot be empty"):
        svc.generate_images(prompt="   ", model_name="gemini-nano-banana-2.1")

    with pytest.raises(GeminiAPIError, match="Unsupported aspect ratio"):
        svc.generate_images(prompt="Cat", model_name="gemini-nano-banana-2.1", aspect_ratio="21:9")

    with pytest.raises(GeminiAPIError, match="Cannot generate"):
        svc.generate_images(prompt="Cat", model_name="gemini-nano-banana-2.1")

    _patch_client(monkeypatch, svc, mode="error")
    with pytest.raises(GeminiAPIError, match="status_code=429"):
        svc.generate_images(prompt="Cat", model_name="gemini-nano-banana-2.1")


def test_enhance_prompt_json_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiClientService(api_key="test-key")
    _patch_client(monkeypatch, svc, mode="enhance_json")
    res = svc.enhance_prompt(original_prompt="A lighthouse", style_context="Oil Painting")
    assert res["original_prompt"] == "A lighthouse"
    assert res["enhanced_prompt"] == "A golden-hour lighthouse"
    assert "35mm" in res["camera_and_environment"]
