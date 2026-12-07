"""Tests for SQLite database operations and storage resolution."""

from __future__ import annotations

from pathlib import Path

from database.db import DatabaseManager, resolve_storage_dir


def test_storage_resolution_explicit(tmp_path: Path) -> None:
    resolved, is_hf, note = resolve_storage_dir(tmp_path / "custom_store")
    assert resolved.exists()
    assert is_hf is False
    assert "custom_store" in note


def test_generation_crud_and_favorites(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_file = db.images_dir / "sample.png"
    img_file.write_bytes(b"pngdata")

    gen_id = db.add_generation(
        prompt="A mountain cabin at dawn",
        enhanced_prompt="A cozy wooden mountain cabin at golden dawn",
        negative_prompt="fog, blur",
        styles=["Photorealistic", "Cinematic"],
        aspect_ratio="16:9",
        model_name="gemini-2.5-flash-image",
        file_path=str(img_file),
        width=1280,
        height=720,
        file_format="PNG",
    )

    rec = db.get_generation(gen_id)
    assert rec is not None
    assert rec["prompt"] == "A mountain cabin at dawn"
    assert rec["styles"] == ["Photorealistic", "Cinematic"]
    assert rec["is_favorite"] is False

    assert db.toggle_favorite_image(gen_id) is True
    assert db.list_generations(favorites_only=True)[0]["id"] == gen_id
    assert db.list_generations(search="cabin", aspect_ratio="16:9")[0]["id"] == gen_id

    # Non-favorite cleared, favorite kept
    other_id = db.add_generation(
        prompt="Temporary sketch",
        model_name="gemini-2.5-flash-image",
        aspect_ratio="1:1",
    )
    removed = db.clear_history(keep_favorites=True)
    assert removed == 1
    assert db.get_generation(other_id) is None
    assert db.get_generation(gen_id) is not None

    assert db.delete_generation(gen_id, delete_file=True) is True
    assert not img_file.exists()


def test_styles_combinations_and_settings(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)

    db.set_favorite_style("builtin_3d_cgi_voxel_art", True)
    assert "builtin_3d_cgi_voxel_art" in db.get_favorite_styles()
    assert db.toggle_favorite_style("builtin_3d_cgi_voxel_art") is False

    db.record_recent_styles(["s1", "s2"])
    db.record_recent_styles(["s1"])
    recents = {r["style_id"]: r["use_count"] for r in db.get_recent_styles()}
    assert recents["s1"] == 2
    assert recents["s2"] == 1

    db.save_style_combination("Cyber Combo", ["s1", "s2"])
    combos = db.list_style_combinations()
    assert len(combos) == 1
    assert combos[0]["style_ids"] == ["s1", "s2"]

    db.update_settings({"image_model": "gemini-3.1-flash-lite-image", "output_format": "WEBP"})
    settings = db.get_all_settings()
    assert settings["image_model"] == "gemini-3.1-flash-lite-image"
    assert settings["output_format"] == "WEBP"

    stats = db.get_dashboard_stats()
    assert stats["saved_combinations"] == 1
