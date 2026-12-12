"""Tests for ImageGeneratorModule (prompt assembly, variations, regeneration, and API failure handling)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from database.db import DatabaseManager
from modules.image_generator import ImageGeneratorModule
from modules.prompt_enhancer import PromptEnhancerModule
from modules.style_explorer import StyleExplorerModule
from services.gemini_client import GeminiAPIError
from services.image_service import ImageService


def _sample_png(color: tuple[int, int, int] = (99, 102, 241)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buf, format="PNG")
    return buf.getvalue()


class _StubGemini:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.prompts_seen: list[str] = []

    def enhance_prompt(self, *, original_prompt: str, style_context: str = "", focus: str = "Balanced", model_name: str | None = None) -> dict[str, Any]:
        return {
            "original_prompt": original_prompt,
            "enhanced_prompt": f"Enhanced: {original_prompt} ({style_context})",
            "visual_details": "vivid",
            "composition_and_lighting": "balanced",
            "camera_and_environment": "studio",
            "preserved_subject_note": "ok",
            "model": "gemini-3.5-flash-lite",
        }

    def generate_images(self, *, prompt: str, model_name: str, aspect_ratio: str = "1:1", num_variations: int = 1) -> dict[str, Any]:
        self.prompts_seen.append(prompt)
        if self.should_fail:
            raise GeminiAPIError("Simulated API outage")
        return {
            "images": [_sample_png((i * 40 % 255, 100, 200)) for i in range(num_variations)],
            "warnings": [],
            "model": model_name,
        }


def test_generate_variations_and_regenerate(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    db.update_settings({"image_model": "gemini-nano-banana-2.1"})
    explorer = StyleExplorerModule(db, img_svc)
    stub = _StubGemini(should_fail=False)
    enhancer = PromptEnhancerModule(db, stub, explorer)  # type: ignore[arg-type]
    generator = ImageGeneratorModule(db, stub, img_svc, explorer, enhancer)  # type: ignore[arg-type]

    result = generator.generate(
        prompt="A floating crystal library",
        style_names=["Fantasy Art", "Ethereal Art"],
        aspect_ratio="16:9",
        num_variations=2,
        negative_prompt="watermark",
        enhance_first=True,
    )
    assert len(result["records"]) == 2
    assert all(Path(r["file_path"]).exists() for r in result["records"])
    assert "Avoid including: watermark" in result["final_prompt"]
    assert len(db.get_recent_styles()) == 2

    parent_id = result["records"][0]["id"]
    regen = generator.regenerate_from_id(parent_id, num_variations=1)
    assert len(regen["records"]) == 1
    assert regen["records"][0]["parent_id"] == parent_id


def test_failed_generation_logs_failure_without_fake_images(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    db.update_settings({"image_model": "gemini-nano-banana-2.1"})
    explorer = StyleExplorerModule(db, img_svc)
    stub = _StubGemini(should_fail=True)
    enhancer = PromptEnhancerModule(db, stub, explorer)  # type: ignore[arg-type]
    generator = ImageGeneratorModule(db, stub, img_svc, explorer, enhancer)  # type: ignore[arg-type]

    with pytest.raises(GeminiAPIError, match="Simulated API outage"):
        generator.generate(prompt="A neon temple", aspect_ratio="1:1", num_variations=1)

    failed_rows = db.list_generations(status="failed")
    assert len(failed_rows) == 1
    assert failed_rows[0]["file_path"] == ""
    assert "Simulated API outage" in failed_rows[0]["error_message"]
    assert db.list_generations(status="success") == []


def test_zero_gemini_image_quota_falls_back_to_free_provider(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    explorer = StyleExplorerModule(db, img_svc)
    stub = _StubGemini(should_fail=False)

    def zero_quota(**kwargs: Any) -> dict[str, Any]:
        raise GeminiAPIError(
            "429 RESOURCE_EXHAUSTED generate_content_free_tier_requests limit: 0"
        )

    stub.generate_images = zero_quota  # type: ignore[method-assign]
    enhancer = PromptEnhancerModule(db, stub, explorer)  # type: ignore[arg-type]
    generator = ImageGeneratorModule(db, stub, img_svc, explorer, enhancer)  # type: ignore[arg-type]
    generator.pollinations.generate_images = lambda **kwargs: {
        "images": [_sample_png()],
        "warnings": [],
        "model": "pollinations-classic",
    }

    result = generator.generate(
        prompt="A glowing blue lotus",
        image_model="gemini-nano-banana-2.1",
    )

    assert result["model"] == "pollinations-classic"
    assert len(result["records"]) == 1
    assert result["records"][0]["model_name"] == "pollinations-classic"
    assert any("zero available image quota" in item.lower() for item in result["warnings"])
