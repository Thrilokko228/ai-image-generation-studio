"""Image Generator module orchestrating prompt assembly, Gemini image generation,
variations, regeneration, and SQLite persistence.
"""

from __future__ import annotations

from typing import Any

from database.db import DatabaseManager
from modules.prompt_enhancer import PromptEnhancerModule
from modules.style_explorer import StyleExplorerModule
from services.gemini_client import GeminiAPIError, GeminiClientService
from services.image_service import ImageService
from services.pollinations_classic import PollinationsClassicClient


class ImageGeneratorModule:
    """Coordinates text-to-image generation, enhancement, variations, and history."""

    def __init__(
        self,
        db: DatabaseManager,
        gemini: GeminiClientService,
        image_service: ImageService,
        style_explorer: StyleExplorerModule,
        prompt_enhancer: PromptEnhancerModule,
    ) -> None:
        self.db = db
        self.gemini = gemini
        self.pollinations = PollinationsClassicClient()
        self.image_service = image_service
        self.style_explorer = style_explorer
        self.prompt_enhancer = prompt_enhancer

    def compose_final_prompt(
        self,
        *,
        base_prompt: str,
        style_names: list[str] | None = None,
        negative_prompt: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        """Combine base prompt, style modifiers, and optional negative constraints."""
        parts = [base_prompt.strip()]
        style_modifier, resolved_styles = self.style_explorer.compose_style_prompt(style_names or [])
        if style_modifier:
            parts.append(f"Visual style direction: {style_modifier}.")
        neg = negative_prompt.strip()
        if neg:
            parts.append(f"Avoid including: {neg}.")
        return " ".join(p for p in parts if p), resolved_styles

    def generate(
        self,
        *,
        prompt: str,
        style_names: list[str] | None = None,
        aspect_ratio: str = "1:1",
        num_variations: int = 1,
        negative_prompt: str = "",
        enhance_first: bool = False,
        image_model: str | None = None,
        output_format: str | None = None,
        parent_id: int | None = None,
    ) -> dict[str, Any]:
        """Generate 1..4 images and persist metadata + files to SQLite."""
        cleaned = prompt.strip()
        if not cleaned:
            raise GeminiAPIError("Please enter a text prompt before generating images.")

        chosen_model = (image_model or self.db.get_setting("image_model", "pollinations-classic")).strip()
        chosen_format = (output_format or self.db.get_setting("output_format", "PNG")).strip().upper()
        styles_list = list(style_names or [])

        enhanced_prompt = ""
        working_prompt = cleaned

        if enhance_first:
            enh_result = self.prompt_enhancer.enhance(
                original_prompt=cleaned,
                selected_styles=styles_list,
                focus="Balanced",
            )
            enhanced_prompt = enh_result["enhanced_prompt"]
            working_prompt = enhanced_prompt

        final_prompt, resolved_styles = self.compose_final_prompt(
            base_prompt=working_prompt,
            style_names=styles_list if not enhance_first else [],
            negative_prompt=negative_prompt,
        )
        # Ensure resolved styles are still recorded even when enhance_first incorporated them
        if enhance_first and styles_list:
            _, resolved_styles = self.style_explorer.compose_style_prompt(styles_list)

        resolved_names = [s["name"] for s in resolved_styles]
        resolved_ids = [s["style_id"] for s in resolved_styles]
        if resolved_ids:
            self.db.record_recent_styles(resolved_ids)
            self.db.set_selected_styles(resolved_ids)

        try:
            if chosen_model == "pollinations-classic":
                api_result = self.pollinations.generate_images(
                    prompt=final_prompt,
                    aspect_ratio=aspect_ratio,
                    num_variations=num_variations,
                )
            else:
                try:
                    api_result = self.gemini.generate_images(
                        prompt=final_prompt,
                        model_name=chosen_model,
                        aspect_ratio=aspect_ratio,
                        num_variations=num_variations,
                    )
                except GeminiAPIError as gemini_exc:
                    # A zero-allocation Gemini image quota cannot be fixed by retrying.
                    # Fall back only for this explicit quota condition, never for arbitrary
                    # model errors, so user-selected providers are not silently replaced.
                    detail = str(gemini_exc).lower()
                    if "resource_exhausted" not in detail or "limit: 0" not in detail:
                        raise
                    api_result = self.pollinations.generate_images(
                        prompt=final_prompt,
                        aspect_ratio=aspect_ratio,
                        num_variations=num_variations,
                    )
                    api_result.setdefault("warnings", []).insert(
                        0,
                        "Gemini reported zero available image quota. This image was generated "
                        "with the free Pollinations Classic provider instead.",
                    )
        except GeminiAPIError as exc:
            self.db.add_generation(
                prompt=cleaned,
                enhanced_prompt=enhanced_prompt,
                negative_prompt=negative_prompt.strip(),
                styles=resolved_names,
                aspect_ratio=aspect_ratio,
                model_name=chosen_model,
                parent_id=parent_id,
                status="failed",
                error_message=str(exc),
            )
            raise

        saved_records: list[dict[str, Any]] = []
        for idx, raw_bytes in enumerate(api_result["images"]):
            file_info = self.image_service.save_generated_image(
                raw_bytes,
                output_format=chosen_format,
                prefix="gen",
            )
            gen_id = self.db.add_generation(
                prompt=cleaned,
                enhanced_prompt=enhanced_prompt or final_prompt,
                negative_prompt=negative_prompt.strip(),
                styles=resolved_names,
                aspect_ratio=aspect_ratio,
                model_name=api_result["model"],
                file_path=file_info["file_path"],
                width=file_info["width"],
                height=file_info["height"],
                file_format=file_info["file_format"],
                is_favorite=False,
                parent_id=parent_id,
                status="success",
            )
            record = self.db.get_generation(gen_id)
            if record:
                saved_records.append(record)

        return {
            "records": saved_records,
            "final_prompt": final_prompt,
            "enhanced_prompt": enhanced_prompt,
            "warnings": api_result.get("warnings", []),
            "model": api_result["model"],
        }

    def regenerate_from_id(
        self,
        generation_id: int,
        *,
        num_variations: int = 1,
        image_model: str | None = None,
    ) -> dict[str, Any]:
        """Regenerate or create variations from an existing generation record."""
        source = self.db.get_generation(generation_id)
        if not source:
            raise GeminiAPIError(f"Generation #{generation_id} was not found.")
        return self.generate(
            prompt=source["prompt"],
            style_names=source.get("styles", []),
            aspect_ratio=source.get("aspect_ratio", "1:1"),
            num_variations=num_variations,
            negative_prompt=source.get("negative_prompt", ""),
            enhance_first=False,
            image_model=image_model or source.get("model_name"),
            output_format=source.get("file_format", "PNG"),
            parent_id=generation_id,
        )
