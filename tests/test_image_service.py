"""Tests for ImageService (Pillow saving, download format conversion, style previews)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from services.image_service import ImageService


def _make_png_bytes(color: tuple[int, int, int, int] = (20, 120, 220, 255)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGBA", (64, 48), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_save_and_export_formats(tmp_path: Path) -> None:
    svc = ImageService(images_dir=tmp_path / "images", previews_dir=tmp_path / "previews")
    png_bytes = _make_png_bytes()

    saved_png = svc.save_generated_image(png_bytes, output_format="PNG", prefix="test")
    assert Path(saved_png["file_path"]).exists()
    assert saved_png["width"] == 64
    assert saved_png["height"] == 48
    assert saved_png["file_format"] == "PNG"

    # JPEG conversion handles RGBA -> RGB cleanly
    saved_jpg = svc.save_generated_image(png_bytes, output_format="JPEG", prefix="test")
    assert saved_jpg["file_format"] == "JPEG"
    assert Path(saved_jpg["file_path"]).suffix == ".jpg"

    webp_export = svc.prepare_download_file(saved_png["file_path"], target_format="WEBP")
    assert Path(webp_export).exists()
    assert Path(webp_export).suffix == ".webp"


def test_prepare_download_missing_file(tmp_path: Path) -> None:
    svc = ImageService(images_dir=tmp_path / "images", previews_dir=tmp_path / "previews")
    with pytest.raises(FileNotFoundError):
        svc.prepare_download_file(tmp_path / "nonexistent.png", target_format="PNG")


def test_style_preview_card_creation(tmp_path: Path) -> None:
    svc = ImageService(images_dir=tmp_path / "images", previews_dir=tmp_path / "previews")
    preview = svc.ensure_style_preview(
        style_id="builtin_fantasy_cyberpunk",
        name="Cyberpunk",
        category="Fantasy & Sci-Fi",
        palette=["#6D28D9", "#22D3EE", "#090617"],
    )
    path = Path(preview)
    assert path.exists()
    with Image.open(path) as img:
        assert img.size == (360, 220)
