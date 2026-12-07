"""Prompt Enhancer module powered by Google Gemini text models."""

from __future__ import annotations

from typing import Any

from database.db import DatabaseManager
from modules.style_explorer import StyleExplorerModule
from services.gemini_client import GeminiClientService


class PromptEnhancerModule:
    """Enhances user prompts while preserving the intended subject."""

    ENHANCEMENT_FOCUSES: tuple[str, ...] = (
        "Balanced",
        "Cinematic & Lighting",
        "Ultra-Detailed",
        "Artistic Composition",
        "Camera & Environment",
    )

    def __init__(
        self,
        db: DatabaseManager,
        gemini: GeminiClientService,
        style_explorer: StyleExplorerModule,
    ) -> None:
        self.db = db
        self.gemini = gemini
        self.style_explorer = style_explorer

    def enhance(
        self,
        *,
        original_prompt: str,
        selected_styles: list[str] | None = None,
        focus: str = "Balanced",
        model_name: str | None = None,
    ) -> dict[str, Any]:
        style_context = ""
        if selected_styles:
            combined, resolved = self.style_explorer.compose_style_prompt(selected_styles)
            if resolved:
                names = ", ".join(s["name"] for s in resolved)
                style_context = f"{names} ({combined})"

        target_model = model_name or self.db.get_setting("text_model", "gemini-3.5-flash-lite")
        return self.gemini.enhance_prompt(
            original_prompt=original_prompt,
            style_context=style_context,
            focus=focus,
            model_name=target_model,
        )
