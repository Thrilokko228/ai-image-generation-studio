"""Tests for PromptEnhancerModule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from database.db import DatabaseManager
from modules.prompt_enhancer import PromptEnhancerModule
from modules.style_explorer import StyleExplorerModule
from services.gemini_client import GeminiAPIError
from services.image_service import ImageService


class _StubGemini:
    def __init__(self) -> None:
        self.last_call: dict[str, Any] = {}

    def enhance_prompt(
        self,
        *,
        original_prompt: str,
        style_context: str = "",
        focus: str = "Balanced",
        model_name: str | None = None,
    ) -> dict[str, Any]:
        if not original_prompt.strip():
            raise GeminiAPIError("Please enter a prompt to enhance.")
        self.last_call = {
            "original_prompt": original_prompt,
            "style_context": style_context,
            "focus": focus,
            "model_name": model_name,
        }
        return {
            "original_prompt": original_prompt.strip(),
            "enhanced_prompt": f"{original_prompt.strip()}, dramatic lighting, ultra detailed",
            "visual_details": "crisp textures",
            "composition_and_lighting": "golden hour rim light",
            "camera_and_environment": "50mm lens",
            "preserved_subject_note": "Preserved original subject.",
            "model": model_name or "gemini-3.5-flash-lite",
        }


def test_prompt_enhancer_forwards_styles_and_preserves_subject(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    explorer = StyleExplorerModule(db, img_svc)
    stub = _StubGemini()
    enhancer = PromptEnhancerModule(db, stub, explorer)  # type: ignore[arg-type]

    res = enhancer.enhance(
        original_prompt="A samurai standing on a bridge",
        selected_styles=["Ukiyo-e", "Moody Aesthetic"],
        focus="Cinematic & Lighting",
    )
    assert "Ukiyo-e" in stub.last_call["style_context"]
    assert "Moody Aesthetic" in stub.last_call["style_context"]
    assert "samurai standing on a bridge" in res["enhanced_prompt"]

    with pytest.raises(GeminiAPIError):
        enhancer.enhance(original_prompt="   ")
