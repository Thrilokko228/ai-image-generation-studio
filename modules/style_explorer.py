"""Style Explorer module containing all 10 categories and 155 curated styles,
plus search, filtering, preview cards, multi-style combinations, favorites,
recently used styles, and custom style creation.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from database.db import DatabaseManager
from services.image_service import ImageService

STYLE_CATEGORIES: list[str] = [
    "Realistic & Photography",
    "3D & CGI",
    "Illustration & Painting",
    "Cartoon & Animation",
    "Fantasy & Sci-Fi",
    "Graphic Design & Digital Art",
    "Traditional & Cultural Art",
    "Creative & Experimental",
    "Material & Texture Styles",
    "Special Visual Styles",
]

STYLE_CATALOG_RAW: dict[str, list[str]] = {
    "Realistic & Photography": [
        "Realistic",
        "Photorealistic",
        "Hyperrealistic",
        "Cinematic",
        "Documentary Photography",
        "Fashion Photography",
        "Portrait Photography",
        "Street Photography",
        "Wildlife Photography",
        "Macro Photography",
        "Aerial Photography",
        "Architectural Photography",
        "Product Photography",
        "Editorial Photography",
        "Film Photography",
    ],
    "3D & CGI": [
        "3D Render",
        "3D Animation",
        "CGI",
        "Pixar-like 3D",
        "Low Poly",
        "High Poly",
        "Isometric 3D",
        "Clay Render",
        "Claymation",
        "Voxel Art",
        "3D Sculpting",
        "Photorealistic 3D",
        "Stylized 3D",
        "Isometric Illustration",
        "3D Character Design",
    ],
    "Illustration & Painting": [
        "Digital Illustration",
        "Digital Painting",
        "Watercolor",
        "Oil Painting",
        "Acrylic Painting",
        "Gouache",
        "Ink Illustration",
        "Pencil Sketch",
        "Charcoal Drawing",
        "Pastel Art",
        "Concept Art",
        "Fantasy Illustration",
        "Editorial Illustration",
        "Children's Book Illustration",
        "Botanical Illustration",
    ],
    "Cartoon & Animation": [
        "Cartoon",
        "Anime",
        "Manga",
        "Chibi",
        "2D Animation",
        "3D Cartoon",
        "Western Cartoon",
        "Japanese Animation",
        "Comic Book",
        "Superhero Comic",
        "Saturday Morning Cartoon",
        "Rubber Hose Animation",
        "Stop Motion",
        "Cutout Animation",
        "Storybook Art",
    ],
    "Fantasy & Sci-Fi": [
        "Fantasy Art",
        "Dark Fantasy",
        "High Fantasy",
        "Sci-Fi",
        "Cyberpunk",
        "Steampunk",
        "Dieselpunk",
        "Solarpunk",
        "Biopunk",
        "Space Art",
        "Futuristic Art",
        "Surrealism",
        "Dreamcore",
        "Horror Art",
        "Gothic Art",
    ],
    "Graphic Design & Digital Art": [
        "Minimalist",
        "Flat Design",
        "Vector Art",
        "Abstract Art",
        "Geometric Art",
        "Pop Art",
        "Pixel Art",
        "Low-Poly Illustration",
        "Line Art",
        "Outline Art",
        "Gradient Art",
        "Duotone",
        "Monochrome",
        "Isometric Art",
        "Infographic Illustration",
    ],
    "Traditional & Cultural Art": [
        "Ukiyo-e",
        "Madhubani",
        "Tanjore Painting",
        "Warli Art",
        "Gond Art",
        "Persian Miniature",
        "Chinese Ink Painting",
        "Japanese Watercolor",
        "Mandala Art",
        "Tribal Art",
        "Aboriginal Art",
        "Folk Art",
        "Renaissance Painting",
        "Baroque Art",
        "Impressionism",
        "Expressionism",
        "Art Nouveau",
        "Art Deco",
    ],
    "Creative & Experimental": [
        "Vaporwave",
        "Synthwave",
        "Glitch Art",
        "Neon Art",
        "Holographic Art",
        "Double Exposure",
        "Collage Art",
        "Paper Cut Art",
        "Paper Craft",
        "Stained Glass",
        "Embroidery Art",
        "Mosaic Art",
        "Graffiti Art",
        "Tattoo Art",
        "Optical Illusion",
        "Psychedelic Art",
        "Surreal Collage",
    ],
    "Material & Texture Styles": [
        "Origami Art",
        "Knitted Art",
        "Crochet Art",
        "Felt Art",
        "Wool Art",
        "Wood Carving",
        "Stone Sculpture",
        "Metal Sculpture",
        "Glass Art",
        "Ceramic Art",
        "Porcelain Art",
        "Sand Art",
        "Wax Sculpture",
        "Paper Quilling",
        "Bead Art",
    ],
    "Special Visual Styles": [
        "Moody Aesthetic",
        "Ethereal Art",
        "Dreamlike",
        "Whimsical Art",
        "Dark Academia",
        "Light Academia",
        "Cottagecore",
        "Retro Art",
        "Vintage Art",
        "Y2K Aesthetic",
        "Memphis Design",
        "Brutalist Design",
        "Bauhaus",
        "Psychedelic Illustration",
        "Noir Style",
    ],
}

_CATEGORY_PALETTES: dict[str, list[list[str]]] = {
    "Realistic & Photography": [
        ["#1E293B", "#38BDF8", "#0F172A"],
        ["#334155", "#F59E0B", "#090D16"],
        ["#27272A", "#10B981", "#18181B"],
    ],
    "3D & CGI": [
        ["#4F46E5", "#06B6D4", "#0F172A"],
        ["#7C3AED", "#EC4899", "#1E1B4B"],
        ["#2563EB", "#22D3EE", "#0B1120"],
    ],
    "Illustration & Painting": [
        ["#B45309", "#F59E0B", "#1C1917"],
        ["#0F766E", "#FBBF24", "#1E293B"],
        ["#9D174D", "#FB7185", "#1F1218"],
    ],
    "Cartoon & Animation": [
        ["#EA580C", "#FACC15", "#1E1B4B"],
        ["#E11D48", "#38BDF8", "#172554"],
        ["#16A34A", "#FDE047", "#14532D"],
    ],
    "Fantasy & Sci-Fi": [
        ["#6D28D9", "#22D3EE", "#090617"],
        ["#BE185D", "#A855F7", "#0F0720"],
        ["#0E7490", "#34D399", "#042F2E"],
    ],
    "Graphic Design & Digital Art": [
        ["#18181B", "#F43F5E", "#09090B"],
        ["#1D4ED8", "#F97316", "#0F172A"],
        ["#0F766E", "#A3E635", "#0B132B"],
    ],
    "Traditional & Cultural Art": [
        ["#991B1B", "#F59E0B", "#1C1917"],
        ["#7E22CE", "#FBBF24", "#2E1065"],
        ["#065F46", "#D97706", "#111827"],
    ],
    "Creative & Experimental": [
        ["#EC4899", "#06B6D4", "#120B2E"],
        ["#8B5CF6", "#10B981", "#090D16"],
        ["#F43F5E", "#F59E0B", "#18181B"],
    ],
    "Material & Texture Styles": [
        ["#92400E", "#FDBA74", "#1C1917"],
        ["#475569", "#CBD5E1", "#0F172A"],
        ["#0369A1", "#E0F2FE", "#0C4A6E"],
    ],
    "Special Visual Styles": [
        ["#4338CA", "#A855F7", "#09090B"],
        ["#78350F", "#D97706", "#1C1917"],
        ["#111827", "#EF4444", "#030712"],
    ],
}

_CATEGORY_MODIFIER_HINTS: dict[str, str] = {
    "Realistic & Photography": "natural optical depth, realistic textures, authentic lens rendering, balanced exposure",
    "3D & CGI": "physically based materials, clean 3D geometry, global illumination, detailed surface shaders",
    "Illustration & Painting": "expressive brushwork, rich pigment texture, artistic composition, hand-crafted aesthetic",
    "Cartoon & Animation": "clean silhouette, expressive linework, vibrant stylized shading, cohesive character appeal",
    "Fantasy & Sci-Fi": "atmospheric world-building, dramatic rim lighting, imaginative environmental storytelling",
    "Graphic Design & Digital Art": "crisp visual hierarchy, intentional negative space, bold shapes, clean vector-grade edges",
    "Traditional & Cultural Art": "authentic heritage motifs, intricate traditional patterns, timeless fine-art craftsmanship",
    "Creative & Experimental": "inventive visual textures, bold color interplay, tactile mixed-media depth",
    "Material & Texture Styles": "tactile physical material surface, realistic fiber/mineral/craft microstructure, studio lighting",
    "Special Visual Styles": "distinctive mood-driven color grading, curated aesthetic atmosphere, cohesive editorial tone",
}


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "style"


class StyleExplorerModule:
    """Manages built-in and custom styles, search, previews, combinations, and favorites."""

    def __init__(self, db: DatabaseManager, image_service: ImageService) -> None:
        self.db = db
        self.image_service = image_service
        self._builtin_styles = self._build_builtin_catalog()

    def _build_builtin_catalog(self) -> list[dict[str, Any]]:
        styles: list[dict[str, Any]] = []
        for category, names in STYLE_CATALOG_RAW.items():
            palettes = _CATEGORY_PALETTES[category]
            cat_hint = _CATEGORY_MODIFIER_HINTS[category]
            for idx, name in enumerate(names):
                sid = f"builtin_{_slugify(category)}_{_slugify(name)}"
                pal = palettes[idx % len(palettes)]
                styles.append(
                    {
                        "style_id": sid,
                        "name": name,
                        "category": category,
                        "description": f"{name} visual style within {category}.",
                        "prompt_modifier": f"in {name} style, {cat_hint}",
                        "tags": [category.lower(), name.lower(), *name.lower().split()],
                        "palette": pal,
                        "is_custom": False,
                    }
                )
        return styles

    def list_all_styles(self) -> list[dict[str, Any]]:
        """Return built-in 155 styles merged with user-created custom styles."""
        custom = self.db.list_custom_styles()
        return [*self._builtin_styles, *custom]

    def get_style_by_id(self, style_id: str) -> dict[str, Any] | None:
        for style in self.list_all_styles():
            if style["style_id"] == style_id:
                return style
        return None

    def get_style_by_name(self, name: str) -> dict[str, Any] | None:
        target = name.strip().lower()
        for style in self.list_all_styles():
            if style["name"].lower() == target:
                return style
        return None

    def get_style_names(self) -> list[str]:
        return [s["name"] for s in self.list_all_styles()]

    def filter_styles(
        self,
        *,
        search: str = "",
        category: str = "All Categories",
        only_favorites: bool = False,
        only_recent: bool = False,
        only_custom: bool = False,
    ) -> list[dict[str, Any]]:
        """Filter styles by search query, category, favorites, recents, or custom flag."""
        all_styles = self.list_all_styles()
        fav_ids = set(self.db.get_favorite_styles())
        recent_rows = self.db.get_recent_styles(limit=50)
        recent_order = {r["style_id"]: idx for idx, r in enumerate(recent_rows)}

        query = search.strip().lower()
        filtered: list[dict[str, Any]] = []

        for style in all_styles:
            sid = style["style_id"]
            if category and category != "All Categories" and style["category"] != category:
                continue
            if only_favorites and sid not in fav_ids:
                continue
            if only_recent and sid not in recent_order:
                continue
            if only_custom and not style.get("is_custom", False):
                continue

            if query:
                haystack = " ".join(
                    [
                        style["name"],
                        style["category"],
                        style["description"],
                        style["prompt_modifier"],
                        " ".join(style.get("tags", [])),
                    ]
                ).lower()
                if query not in haystack:
                    continue

            enriched = dict(style)
            enriched["is_favorite"] = sid in fav_ids
            filtered.append(enriched)

        if only_recent:
            filtered.sort(key=lambda s: recent_order.get(s["style_id"], 9999))

        return filtered

    def build_gallery_items(self, styles: list[dict[str, Any]]) -> list[tuple[str, str]]:
        """Generate (preview_image_path, caption) pairs for Gradio Gallery."""
        fav_ids = set(self.db.get_favorite_styles())
        items: list[tuple[str, str]] = []
        for style in styles:
            preview_path = self.image_service.ensure_style_preview(
                style_id=style["style_id"],
                name=style["name"],
                category=style["category"],
                palette=style.get("palette"),
            )
            star = "★ " if style["style_id"] in fav_ids else ""
            custom_tag = " [Custom]" if style.get("is_custom") else ""
            caption = f"{star}{style['name']}{custom_tag} — {style['category']}"
            items.append((preview_path, caption))
        return items

    def compose_style_prompt(self, style_names_or_ids: list[str]) -> tuple[str, list[dict[str, Any]]]:
        """Resolve selected style names/IDs into a combined prompt modifier string."""
        resolved: list[dict[str, Any]] = []
        seen: set[str] = set()
        for token in style_names_or_ids:
            style = self.get_style_by_id(token) or self.get_style_by_name(token)
            if style and style["style_id"] not in seen:
                seen.add(style["style_id"])
                resolved.append(style)

        if not resolved:
            return "", []

        modifiers = [s["prompt_modifier"] for s in resolved]
        combined = "; ".join(modifiers)
        return combined, resolved

    def create_custom_style(
        self,
        *,
        name: str,
        category: str,
        description: str,
        prompt_modifier: str,
        tags_csv: str = "",
        primary_color: str = "#6366F1",
        accent_color: str = "#EC4899",
    ) -> dict[str, Any]:
        """Persist a new custom style and generate its preview card."""
        clean_name = name.strip()
        clean_modifier = prompt_modifier.strip()
        if not clean_name:
            raise ValueError("Custom style name is required.")
        if not clean_modifier:
            raise ValueError("Custom style prompt modifier is required.")
        if self.get_style_by_name(clean_name) is not None:
            raise ValueError(f"A style named '{clean_name}' already exists.")

        clean_cat = category.strip() or "Special Visual Styles"
        clean_desc = description.strip() or f"Custom user style: {clean_name}"
        tags = [t.strip().lower() for t in tags_csv.split(",") if t.strip()]
        palette = [primary_color or "#6366F1", accent_color or "#EC4899", "#0F172A"]

        digest = hashlib.sha1(clean_name.encode("utf-8")).hexdigest()[:6]
        style_id = f"custom_{_slugify(clean_name)}_{digest}"

        self.db.add_custom_style(
            style_id=style_id,
            name=clean_name,
            category=clean_cat,
            description=clean_desc,
            prompt_modifier=clean_modifier,
            tags=tags,
            palette=palette,
        )
        self.image_service.ensure_style_preview(
            style_id=style_id,
            name=clean_name,
            category=clean_cat,
            palette=palette,
        )
        return self.get_style_by_id(style_id) or {}

    def save_combination(self, name: str, selected_names: list[str]) -> str:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Please provide a name for the style combination.")
        _, resolved = self.compose_style_prompt(selected_names)
        if not resolved:
            raise ValueError("Select at least one style before saving a combination.")
        self.db.save_style_combination(clean_name, [s["style_id"] for s in resolved])
        return clean_name

    def load_combination_names(self, combo_name: str) -> list[str]:
        for combo in self.db.list_style_combinations():
            if combo["name"] == combo_name:
                names: list[str] = []
                for sid in combo["style_ids"]:
                    style = self.get_style_by_id(sid)
                    if style:
                        names.append(style["name"])
                return names
        return []
