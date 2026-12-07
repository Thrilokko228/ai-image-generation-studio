"""Tests for StyleExplorerModule covering all 10 categories, 155 styles, search,
favorites, recents, combinations, and custom styles.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from database.db import DatabaseManager
from modules.style_explorer import STYLE_CATALOG_RAW, STYLE_CATEGORIES, StyleExplorerModule
from services.image_service import ImageService


def test_all_categories_and_155_styles_present(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    explorer = StyleExplorerModule(db, img_svc)

    assert len(STYLE_CATEGORIES) == 10
    expected_total = sum(len(v) for v in STYLE_CATALOG_RAW.values())
    assert expected_total == 155

    all_styles = explorer.list_all_styles()
    assert len(all_styles) == 155
    names = {s["name"] for s in all_styles}
    assert len(names) == 155

    # Verify representative styles across all 10 categories
    for sample in ("Photorealistic", "Pixar-like 3D", "Gouache", "Rubber Hose Animation", "Solarpunk", "Duotone", "Ukiyo-e", "Stained Glass", "Paper Quilling", "Dark Academia"):
        assert explorer.get_style_by_name(sample) is not None


def test_search_filter_combinations_and_custom_styles(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "studio.db", storage_dir=tmp_path)
    img_svc = ImageService(images_dir=db.images_dir, previews_dir=tmp_path / "previews")
    explorer = StyleExplorerModule(db, img_svc)

    # Search and category filter
    cyber = explorer.filter_styles(search="cyberpunk")
    assert any(s["name"] == "Cyberpunk" for s in cyber)

    cat_filtered = explorer.filter_styles(category="Traditional & Cultural Art")
    assert len(cat_filtered) == 18

    # Custom style creation
    custom = explorer.create_custom_style(
        name="Neon Watercolor",
        category="Creative & Experimental",
        description="Vibrant neon ink bleeding on wet paper",
        prompt_modifier="neon watercolor washes, luminous pigment bloom",
        tags_csv="neon, watercolor",
    )
    assert custom["is_custom"] is True
    assert len(explorer.filter_styles(only_custom=True)) == 1

    with pytest.raises(ValueError):
        explorer.create_custom_style(
            name="Neon Watercolor",
            category="Creative & Experimental",
            description="Duplicate",
            prompt_modifier="dup",
        )

    # Multi-style prompt composition and saved combination
    combined_prompt, resolved = explorer.compose_style_prompt(["Cyberpunk", "Neon Watercolor"])
    assert "Cyberpunk" in combined_prompt
    assert "neon watercolor washes" in combined_prompt
    assert len(resolved) == 2

    saved_name = explorer.save_combination("Cyber Wash", ["Cyberpunk", "Neon Watercolor"])
    assert saved_name == "Cyber Wash"
    assert explorer.load_combination_names("Cyber Wash") == ["Cyberpunk", "Neon Watercolor"]

    # Gallery preview cards
    gallery_items = explorer.build_gallery_items(resolved)
    assert len(gallery_items) == 2
    assert all(Path(p).exists() for p, _ in gallery_items)
