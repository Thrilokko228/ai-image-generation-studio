"""Image processing, storage, export, and style-preview rendering via Pillow."""

from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SUPPORTED_OUTPUT_FORMATS = ("PNG", "JPEG", "WEBP")


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = (99, 102, 241)) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return fallback
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return fallback


def _lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


class ImageService:
    """Handles Pillow decoding, format conversion, file saving, and style preview cards."""

    def __init__(self, images_dir: str | Path, previews_dir: str | Path | None = None) -> None:
        self.images_dir = Path(images_dir)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.previews_dir = (
            Path(previews_dir)
            if previews_dir is not None
            else Path(__file__).resolve().parent.parent / "assets" / "style_previews"
        )
        self.previews_dir.mkdir(parents=True, exist_ok=True)

    def save_generated_image(
        self,
        image_bytes: bytes,
        *,
        output_format: str = "PNG",
        prefix: str = "studio",
    ) -> dict[str, Any]:
        """Decode raw image bytes via Pillow and persist to disk."""
        fmt = output_format.upper().strip()
        if fmt == "JPG":
            fmt = "JPEG"
        if fmt not in SUPPORTED_OUTPUT_FORMATS:
            fmt = "PNG"

        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            to_save = img.convert("RGB") if fmt == "JPEG" and img.mode not in ("RGB", "L") else img.copy()

            ext = "jpg" if fmt == "JPEG" else fmt.lower()
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}.{ext}"
            out_path = self.images_dir / filename

            save_kwargs: dict[str, Any] = {}
            if fmt in ("JPEG", "WEBP"):
                save_kwargs["quality"] = 95
            to_save.save(out_path, format=fmt, **save_kwargs)

        return {
            "file_path": str(out_path),
            "width": int(width),
            "height": int(height),
            "file_format": fmt,
        }

    def prepare_download_file(self, source_path: str | Path, target_format: str = "PNG") -> str:
        """Return a file path in the requested download format."""
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Image file not found: {source_path}")

        fmt = target_format.upper().strip()
        if fmt == "JPG":
            fmt = "JPEG"
        if fmt not in SUPPORTED_OUTPUT_FORMATS:
            fmt = "PNG"

        ext = "jpg" if fmt == "JPEG" else fmt.lower()
        if src.suffix.lower().lstrip(".") == ext:
            return str(src)

        export_dir = self.images_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        out_path = export_dir / f"{src.stem}.{ext}"

        with Image.open(src) as img:
            to_save = img.convert("RGB") if fmt == "JPEG" and img.mode not in ("RGB", "L") else img.copy()
            save_kwargs: dict[str, Any] = {"quality": 95} if fmt in ("JPEG", "WEBP") else {}
            to_save.save(out_path, format=fmt, **save_kwargs)

        return str(out_path)

    def ensure_style_preview(
        self,
        *,
        style_id: str,
        name: str,
        category: str,
        palette: list[str] | None = None,
    ) -> str:
        """Create or return a cached visual swatch preview card for a style."""
        out_path = self.previews_dir / f"{style_id}.png"
        if out_path.exists():
            return str(out_path)

        colors = palette or ["#4F46E5", "#EC4899", "#0F172A"]
        c1 = _hex_to_rgb(colors[0], (79, 70, 229))
        c2 = _hex_to_rgb(colors[1] if len(colors) > 1 else colors[0], (236, 72, 153))
        c3 = _hex_to_rgb(colors[2] if len(colors) > 2 else "#0F172A", (15, 23, 42))

        width, height = 360, 220
        img = Image.new("RGB", (width, height), c3)
        draw = ImageDraw.Draw(img)

        # Smooth diagonal-inspired vertical gradient backdrop
        for y in range(height):
            t = y / max(1, height - 1)
            row_col = _lerp_color(c1, c3, t * 0.85)
            draw.line([(0, y), (width, y)], fill=row_col)

        # Deterministic geometric motifs seeded by style_id hash
        digest = hashlib.sha256(style_id.encode("utf-8")).digest()
        cx = 230 + (digest[0] % 80)
        cy = 55 + (digest[1] % 60)
        r1 = 42 + (digest[2] % 34)
        draw.ellipse([cx - r1, cy - r1, cx + r1, cy + r1], fill=c2)

        r2 = 24 + (digest[3] % 22)
        cx2 = 200 + (digest[4] % 110)
        cy2 = 120 + (digest[5] % 55)
        accent = _lerp_color(c1, (255, 255, 255), 0.35)
        draw.ellipse([cx2 - r2, cy2 - r2, cx2 + r2, cy2 + r2], outline=accent, width=3)

        # Subtle grid lines on upper-right area
        grid_col = _lerp_color(c1, (255, 255, 255), 0.18)
        for gx in range(210, 350, 24):
            draw.line([(gx, 16), (gx, 140)], fill=grid_col, width=1)

        # Bottom dark scrim for legible typography
        for y in range(130, height):
            t = (y - 130) / (height - 130)
            base_px = img.getpixel((10, y))
            darkened = _lerp_color(base_px, (10, 14, 24), 0.55 + 0.35 * t)
            draw.line([(0, y), (width, y)], fill=darkened)

        font_title = ImageFont.load_default()
        font_cat = ImageFont.load_default()

        # Color swatch dots
        for idx, col in enumerate((c1, c2, c3)):
            x0 = 18 + idx * 18
            draw.ellipse([x0, 18, x0 + 12, 30], fill=col, outline=(255, 255, 255), width=1)

        draw.text((18, 152), category.upper()[:34], fill=(186, 200, 226), font=font_cat)
        draw.text((18, 174), name[:32], fill=(255, 255, 255), font=font_title)

        img.save(out_path, format="PNG")
        return str(out_path)
