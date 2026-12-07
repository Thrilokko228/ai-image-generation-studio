"""Gallery, Favorites, and Generation History management module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from database.db import DatabaseManager
from services.image_service import ImageService


class GalleryManager:
    """Provides filtered image galleries, favorites views, history tables, and downloads."""

    def __init__(self, db: DatabaseManager, image_service: ImageService) -> None:
        self.db = db
        self.image_service = image_service

    def get_gallery_records(
        self,
        *,
        search: str = "",
        aspect_ratio: str = "All",
        favorites_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        records = self.db.list_generations(
            search=search,
            aspect_ratio=aspect_ratio,
            favorites_only=favorites_only,
            status="success",
            limit=limit,
        )
        return [r for r in records if r.get("file_path") and Path(r["file_path"]).exists()]

    def to_gradio_gallery(self, records: list[dict[str, Any]]) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for r in records:
            star = "★ " if r.get("is_favorite") else ""
            short_prompt = r["prompt"][:48] + ("..." if len(r["prompt"]) > 48 else "")
            caption = f"#{r['id']} {star}[{r['aspect_ratio']}] {short_prompt}"
            items.append((r["file_path"], caption))
        return items

    def format_record_details(self, record: dict[str, Any] | None) -> str:
        if not record:
            return "Select an image to inspect its prompt, styles, model, and dimensions."
        styles_str = ", ".join(record.get("styles", [])) or "None"
        fav_badge = "Yes (★ Favorite)" if record.get("is_favorite") else "No"
        lines = [
            f"### Generation #{record['id']}",
            f"- **Status:** {record.get('status', 'success')}",
            f"- **Favorite:** {fav_badge}",
            f"- **Model:** `{record.get('model_name', '')}`",
            f"- **Aspect Ratio:** `{record.get('aspect_ratio', '1:1')}` | **Dimensions:** `{record.get('width', 0)}x{record.get('height', 0)}` | **Format:** `{record.get('file_format', 'PNG')}`",
            f"- **Styles:** {styles_str}",
            f"- **Created:** {record.get('created_at', '')}",
            f"\n**Original Prompt:**\n> {record.get('prompt', '')}",
        ]
        if record.get("enhanced_prompt"):
            lines.append(f"\n**Final / Enhanced Prompt:**\n> {record['enhanced_prompt']}")
        if record.get("negative_prompt"):
            lines.append(f"\n**Negative Constraints:** `{record['negative_prompt']}`")
        if record.get("error_message"):
            lines.append(f"\n**Error:** {record['error_message']}")
        return "\n".join(lines)

    def get_history_table(
        self,
        *,
        search: str = "",
        aspect_ratio: str = "All",
        status: str = "All",
        limit: int = 100,
    ) -> list[list[Any]]:
        rows = self.db.list_generations(
            search=search,
            aspect_ratio=aspect_ratio,
            status=status,
            limit=limit,
        )
        table: list[list[Any]] = []
        for r in rows:
            table.append(
                [
                    r["id"],
                    r["created_at"],
                    r["prompt"][:80] + ("..." if len(r["prompt"]) > 80 else ""),
                    ", ".join(r.get("styles", [])) or "-",
                    r["aspect_ratio"],
                    r["model_name"],
                    "★" if r["is_favorite"] else "-",
                    r["status"],
                ]
            )
        return table

    def prepare_download(self, generation_id: int, target_format: str = "PNG") -> str:
        rec = self.db.get_generation(generation_id)
        if not rec or not rec.get("file_path"):
            raise FileNotFoundError(f"No image file available for generation #{generation_id}.")
        return self.image_service.prepare_download_file(rec["file_path"], target_format=target_format)
