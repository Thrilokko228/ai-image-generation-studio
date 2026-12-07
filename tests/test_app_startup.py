"""Tests for GalleryManager and application startup."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from database.db import DatabaseManager
from modules.gallery import GalleryManager
from services.image_service import ImageService


def test_gallery_manager_workflow(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    gallery = GalleryManager(db, img_svc)

    buf = io.BytesIO()
    Image.new("RGB", (100, 100), (15, 180, 120)).save(buf, format="PNG")
    saved = img_svc.save_generated_image(buf.getvalue(), output_format="PNG")

    gid = db.add_generation(
        prompt="Botanical greenhouse",
        styles=["Watercolor"],
        aspect_ratio="4:3",
        model_name="gemini-2.5-flash-image",
        file_path=saved["file_path"],
        width=saved["width"],
        height=saved["height"],
        file_format=saved["file_format"],
    )

    recs = gallery.get_gallery_records()
    assert len(recs) == 1
    items = gallery.to_gradio_gallery(recs)
    assert len(items) == 1
    assert "Botanical greenhouse" in items[0][1]

    details = gallery.format_record_details(recs[0])
    assert "Watercolor" in details

    exported = gallery.prepare_download(gid, target_format="JPEG")
    assert Path(exported).exists()
    assert Path(exported).suffix == ".jpg"

    table = gallery.get_history_table()
    assert len(table) == 1
    assert table[0][0] == gid


def test_gradio_app_startup(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    pytest.importorskip("plotly")
    from app import StudioServices, create_app

    services = StudioServices(db_path=str(tmp_path / "studio.db"), storage_dir=str(tmp_path))
    demo, svc = create_app(services)
    assert demo is not None
    assert len(svc.style_explorer.list_all_styles()) == 155
