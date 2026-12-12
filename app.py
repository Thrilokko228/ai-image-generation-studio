"""AI Image Generation Studio — Main Gradio Application.

Independent AI Image Generation Studio built with Google Gen AI SDK (`google-genai`),
Gradio, Pillow, Plotly, and SQLite.
"""

from __future__ import annotations

import inspect
import os
from typing import Any

import gradio as gr
import plotly.graph_objects as go
from dotenv import load_dotenv

from database.db import DatabaseManager
from modules.gallery import GalleryManager
from modules.image_generator import ImageGeneratorModule
from modules.prompt_enhancer import PromptEnhancerModule
from modules.style_explorer import STYLE_CATEGORIES, StyleExplorerModule
from services.gemini_client import (
    DEFAULT_IMAGE_MODELS,
    DEFAULT_TEXT_MODELS,
    SUPPORTED_ASPECT_RATIOS,
    GeminiAPIError,
    GeminiClientService,
)
from services.image_service import SUPPORTED_OUTPUT_FORMATS, ImageService

load_dotenv()

CUSTOM_CSS = """
.studio-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
    color: #f8fafc;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 14px;
    border: 1px solid rgba(148, 163, 184, 0.2);
}
.studio-header h1 {
    margin: 0 0 6px 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #ffffff;
}
.studio-header p {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.95rem;
}
.kpi-card {
    background: rgba(15, 23, 42, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 12px;
    padding: 14px 16px;
}
"""


class StudioServices:
    """Dependency container holding database, service clients, and feature modules."""

    def __init__(self, db_path: str | None = None, storage_dir: str | None = None) -> None:
        self.db = DatabaseManager(db_path=db_path, storage_dir=storage_dir)
        self.image_service = ImageService(images_dir=self.db.images_dir)
        self.gemini = GeminiClientService()
        self.style_explorer = StyleExplorerModule(self.db, self.image_service)
        self.prompt_enhancer = PromptEnhancerModule(self.db, self.gemini, self.style_explorer)
        self.image_generator = ImageGeneratorModule(
            self.db,
            self.gemini,
            self.image_service,
            self.style_explorer,
            self.prompt_enhancer,
        )
        self.gallery = GalleryManager(self.db, self.image_service)


def _build_dashboard_chart(stats: dict[str, Any]) -> go.Figure:
    ar_data = stats.get("aspect_ratio_breakdown", [])
    fig = go.Figure()
    if ar_data:
        fig.add_trace(
            go.Bar(
                x=[item["aspect_ratio"] for item in ar_data],
                y=[item["count"] for item in ar_data],
                marker_color="#6366f1",
                name="Images by Aspect Ratio",
            )
        )
        fig.update_layout(
            title="Generated Images by Aspect Ratio",
            xaxis_title="Aspect Ratio",
            yaxis_title="Count",
            template="plotly_white",
            height=300,
            margin=dict(l=30, r=20, t=45, b=35),
        )
    else:
        fig.add_annotation(
            text="No successful image generations yet. Generate your first image to see analytics.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#64748b"),
        )
        fig.update_layout(
            title="Generated Images by Aspect Ratio",
            template="plotly_white",
            height=300,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
    return fig


def _format_dashboard_kpis(services: StudioServices) -> str:
    stats = services.db.get_dashboard_stats()
    all_styles_count = len(services.style_explorer.list_all_styles())
    api_configured = bool(
        os.getenv("GEMINI_API_KEY", "").strip()
        and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
    )
    api_status = "Configured (`GEMINI_API_KEY` set)" if api_configured else "Not Set (configure `.env` or Space Secret)"
    storage_mode = "Persistent (`/data`)" if services.db.is_persistent_storage else "Local / Container Disk"
    return (
        f"### Studio Overview\n"
        f"| Metric | Value | Metric | Value |\n"
        f"| :--- | :--- | :--- | :--- |\n"
        f"| **Generated Images** | {stats['total_images']} | **Favorite Images** | {stats['favorite_images']} |\n"
        f"| **Available Styles** | {all_styles_count} ({stats['custom_styles']} custom) | **Favorite Styles** | {stats['favorite_styles']} |\n"
        f"| **Saved Combinations** | {stats['saved_combinations']} | **Failed Attempts** | {stats['failed_generations']} |\n"
        f"| **Gemini API Key** | {api_status} | **Storage Mode** | {storage_mode} |"
    )


def create_app(services: StudioServices | None = None) -> tuple[gr.Blocks, StudioServices]:
    """Construct the complete Gradio Blocks application."""
    svc = services or StudioServices()
    initial_settings = svc.db.get_all_settings()
    all_style_names = svc.style_explorer.get_style_names()
    saved_combos = [c["name"] for c in svc.db.list_style_combinations()]
    initial_selected_ids = svc.db.get_selected_styles()
    initial_selected_names = [
        s["name"] for sid in initial_selected_ids if (s := svc.style_explorer.get_style_by_id(sid)) is not None
    ]

    blocks_kwargs: dict[str, Any] = {"title": "AI Image Generation Studio"}
    sig = inspect.signature(gr.Blocks.__init__)
    if "theme" in sig.parameters:
        blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate")
    if "css" in sig.parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="studio-header">
                <h1>AI Image Generation Studio</h1>
                <p>Free Pollinations Image Generation &bull; Gemini Prompt Enhancement &bull; 155+ Curated Styles &bull; Intelligent Prompt Enhancement &bull; Local &amp; HF Persistent SQLite Gallery</p>
            </div>
            """
        )

        # Shared application states
        gen_output_records_state = gr.State([])
        selected_gen_id_state = gr.State(None)
        last_prompt_state = gr.State("")
        last_styles_state = gr.State([])
        last_ar_state = gr.State("1:1")
        last_neg_state = gr.State("")

        explorer_styles_state = gr.State([])
        explorer_focused_style_id_state = gr.State(None)

        gallery_records_state = gr.State([])
        gallery_selected_id_state = gr.State(None)

        fav_records_state = gr.State([])
        fav_selected_id_state = gr.State(None)

        with gr.Tabs(selected="tab_dashboard") as main_tabs:
            # ==============================================================
            # 1. DASHBOARD
            # ==============================================================
            with gr.Tab("Dashboard", id="tab_dashboard"):
                dash_kpis = gr.Markdown(_format_dashboard_kpis(svc))
                with gr.Row():
                    dash_go_gen_btn = gr.Button("Open Image Generator", variant="primary")
                    dash_go_styles_btn = gr.Button("Explore 155+ Styles")
                    dash_go_enhancer_btn = gr.Button("Enhance a Prompt")
                    dash_refresh_btn = gr.Button("Refresh Dashboard")
                with gr.Row():
                    with gr.Column(scale=1):
                        dash_chart = gr.Plot(value=_build_dashboard_chart(svc.db.get_dashboard_stats()))
                    with gr.Column(scale=1):
                        gr.Markdown("#### Recent Creations")
                        recent_recs = svc.gallery.get_gallery_records(limit=6)
                        dash_recent_gallery = gr.Gallery(
                            value=svc.gallery.to_gradio_gallery(recent_recs),
                            columns=3,
                            height=300,
                            object_fit="cover",
                            show_label=False,
                        )

            # ==============================================================
            # 2. IMAGE GENERATOR
            # ==============================================================
            with gr.Tab("Image Generator", id="tab_generator"):
                gr.Markdown(
                    "> **Billing Tier Note:** Google AI Studio requires a **Paid Tier** (billing enabled) for image generation (`gemini-nano-banana-2.1` / `gemini-3.1-flash-lite-image`), while text & prompt enhancement tools (`gemini-3.5-flash-lite`) work on the **Free Tier**."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        gen_prompt = gr.Textbox(
                            label="Text Prompt",
                            placeholder="Describe the image you want to create (subject, scene, mood, details)...",
                            lines=4,
                        )
                        gen_negative = gr.Textbox(
                            label="Avoid / Negative Constraints (Optional)",
                            placeholder="e.g. blurry, watermark, text overlay, extra limbs",
                            lines=1,
                        )
                        with gr.Row():
                            gen_aspect_ratio = gr.Radio(
                                choices=list(SUPPORTED_ASPECT_RATIOS),
                                value=initial_settings.get("default_aspect_ratio", "1:1"),
                                label="Aspect Ratio",
                            )
                            gen_variations = gr.Slider(
                                minimum=1,
                                maximum=4,
                                step=1,
                                value=int(initial_settings.get("default_variations", "1") or 1),
                                label="Variations Count",
                            )
                        with gr.Row():
                            gen_styles = gr.Dropdown(
                                choices=all_style_names,
                                value=initial_selected_names,
                                multiselect=True,
                                label="Selected Styles (Single or Multi-Style Combination)",
                            )
                            gen_combo_picker = gr.Dropdown(
                                choices=saved_combos,
                                value=None,
                                label="Load Saved Style Combination",
                            )
                        with gr.Row():
                            gen_model = gr.Dropdown(
                                choices=DEFAULT_IMAGE_MODELS,
                                value=initial_settings.get("image_model", "pollinations-classic"),
                                allow_custom_value=True,
                                label="Gemini Image Model",
                            )
                            gen_auto_enhance = gr.Checkbox(
                                value=initial_settings.get("auto_enhance", "false").lower() == "true",
                                label="Auto-Enhance Prompt with Gemini before Generating",
                            )
                        with gr.Row():
                            gen_btn = gr.Button("Generate Images", variant="primary")
                            gen_fill_sample_btn = gr.Button("Fill Sample Data")
                            gen_regen_btn = gr.Button("Regenerate")
                            gen_var_btn = gr.Button("Generate 3 Variations")
                            gen_inline_enhance_btn = gr.Button("Enhance Prompt Only")
                        gen_status = gr.Markdown("Ready. Enter a prompt and click **Generate Images**.")

                    with gr.Column(scale=6):
                        gen_gallery = gr.Gallery(
                            label="Generated Output",
                            columns=2,
                            height=440,
                            object_fit="contain",
                        )
                        with gr.Row():
                            gen_fav_btn = gr.Button("Toggle Favorite")
                            gen_dl_format = gr.Dropdown(
                                choices=list(SUPPORTED_OUTPUT_FORMATS),
                                value=initial_settings.get("output_format", "PNG"),
                                label="Download Format",
                                scale=1,
                            )
                            gen_prepare_dl_btn = gr.Button("Prepare Download")
                            gen_download_btn = gr.DownloadButton(
                                label="Download Image",
                                visible=False,
                            )
                        gen_inspector = gr.Markdown("Generated image metadata and enhanced prompt will appear here.")

            # ==============================================================
            # 3. STYLE EXPLORER
            # ==============================================================
            with gr.Tab("Style Explorer", id="tab_styles"):
                with gr.Row():
                    style_search = gr.Textbox(
                        label="Search Styles",
                        placeholder="Search by style name, keyword, or texture (e.g., Cyberpunk, Watercolor, Ukiyo-e)...",
                        scale=3,
                    )
                    style_category = gr.Dropdown(
                        choices=["All Categories", *STYLE_CATEGORIES],
                        value="All Categories",
                        label="Category Filter",
                        scale=2,
                    )
                with gr.Row():
                    style_only_fav = gr.Checkbox(label="Favorites Only", value=False)
                    style_only_recent = gr.Checkbox(label="Recently Used", value=False)
                    style_only_custom = gr.Checkbox(label="Custom Styles Only", value=False)
                    style_count_md = gr.Markdown(f"Showing **{len(all_style_names)}** styles")

                with gr.Row():
                    with gr.Column(scale=7):
                        init_styles = svc.style_explorer.filter_styles()
                        style_gallery = gr.Gallery(
                            label="Visual Style Library Preview",
                            value=svc.style_explorer.build_gallery_items(init_styles),
                            columns=4,
                            height=460,
                            object_fit="cover",
                        )
                    with gr.Column(scale=4):
                        style_inspector_md = gr.Markdown(
                            "Click any style card in the gallery to inspect its prompt modifiers and tags."
                        )
                        with gr.Row():
                            style_add_sel_btn = gr.Button("Add to Selection", variant="primary")
                            style_fav_btn = gr.Button("★ Toggle Favorite")
                            style_del_custom_btn = gr.Button("Delete Custom", variant="stop")

                        gr.Markdown("---")
                        style_tray = gr.Dropdown(
                            choices=all_style_names,
                            value=initial_selected_names,
                            multiselect=True,
                            label="Active Style Combination Tray",
                        )
                        style_apply_gen_btn = gr.Button("Apply Styles to Image Generator", variant="primary")
                        with gr.Row():
                            combo_name_input = gr.Textbox(label="Combination Name", placeholder="e.g. Neon Noir 3D")
                            save_combo_btn = gr.Button("Save Combination")
                        style_action_status = gr.Markdown("")

                with gr.Accordion("Create Custom Style", open=False):
                    with gr.Row():
                        cs_name = gr.Textbox(label="Style Name", placeholder="e.g. Bioluminescent Ink")
                        cs_category = gr.Dropdown(
                            choices=STYLE_CATEGORIES,
                            value="Creative & Experimental",
                            label="Category",
                        )
                    cs_desc = gr.Textbox(label="Description", placeholder="Short visual description of the style")
                    cs_modifier = gr.Textbox(
                        label="Prompt Modifier",
                        placeholder="e.g. bioluminescent cyan ink washes, glowing botanical veins, deep obsidian paper",
                    )
                    with gr.Row():
                        cs_tags = gr.Textbox(label="Tags (comma-separated)", placeholder="glowing, ink, botanical")
                        cs_primary = gr.Textbox(label="Primary Swatch Hex", value="#06B6D4")
                        cs_accent = gr.Textbox(label="Accent Swatch Hex", value="#8B5CF6")
                    with gr.Row():
                        cs_create_btn = gr.Button("Create Custom Style", variant="primary")
                        cs_fill_sample_btn = gr.Button("Fill Sample Data")

            # ==============================================================
            # 4. PROMPT ENHANCER
            # ==============================================================
            with gr.Tab("Prompt Enhancer", id="tab_enhancer"):
                with gr.Row():
                    with gr.Column(scale=5):
                        enh_input = gr.Textbox(
                            label="Original User Prompt",
                            placeholder="e.g. A lighthouse on a cliff during a storm",
                            lines=4,
                        )
                        with gr.Row():
                            enh_styles = gr.Dropdown(
                                choices=all_style_names,
                                value=[],
                                multiselect=True,
                                label="Optional Style Context",
                            )
                            enh_focus = gr.Dropdown(
                                choices=list(PromptEnhancerModule.ENHANCEMENT_FOCUSES),
                                value="Balanced",
                                label="Enhancement Focus",
                            )
                        with gr.Row():
                            enh_run_btn = gr.Button("Enhance Prompt with Gemini", variant="primary")
                            enh_fill_sample_btn = gr.Button("Fill Sample Data")
                            enh_send_btn = gr.Button("Send Enhanced Prompt to Generator")
                        enh_status = gr.Markdown("Enter a base prompt and click **Enhance Prompt with Gemini**.")

                with gr.Row():
                    enh_original_display = gr.Textbox(label="Original Prompt (Preserved Subject)", lines=5, interactive=False)
                    enh_enhanced_display = gr.Textbox(label="Gemini Enhanced Prompt", lines=5, interactive=True)

                with gr.Row():
                    enh_visual_md = gr.Markdown("**Visual Details:** —")
                    enh_lighting_md = gr.Markdown("**Composition & Lighting:** —")
                    enh_camera_md = gr.Markdown("**Camera & Environment:** —")

            # ==============================================================
            # 5. IMAGE GALLERY
            # ==============================================================
            with gr.Tab("Image Gallery", id="tab_gallery"):
                with gr.Row():
                    gal_search = gr.Textbox(label="Search Gallery", placeholder="Search prompts, styles, or models...", scale=3)
                    gal_ar_filter = gr.Dropdown(
                        choices=["All", *SUPPORTED_ASPECT_RATIOS],
                        value="All",
                        label="Aspect Ratio",
                        scale=1,
                    )
                    gal_refresh_btn = gr.Button("Refresh Gallery", scale=1)

                with gr.Row():
                    with gr.Column(scale=7):
                        init_gal = svc.gallery.get_gallery_records()
                        gal_grid = gr.Gallery(
                            label="Saved Creations",
                            value=svc.gallery.to_gradio_gallery(init_gal),
                            columns=4,
                            height=480,
                            object_fit="cover",
                        )
                    with gr.Column(scale=4):
                        gal_inspector = gr.Markdown("Select an image from the gallery to view metadata and actions.")
                        with gr.Row():
                            gal_fav_btn = gr.Button("Toggle Favorite")
                            gal_regen_btn = gr.Button("Regenerate")
                        with gr.Row():
                            gal_var_btn = gr.Button("3 Variations")
                            gal_del_btn = gr.Button("Delete Image", variant="stop")
                        with gr.Row():
                            gal_dl_fmt = gr.Dropdown(
                                choices=list(SUPPORTED_OUTPUT_FORMATS),
                                value=initial_settings.get("output_format", "PNG"),
                                label="Format",
                            )
                            gal_prep_dl_btn = gr.Button("Prepare Download")
                        gal_download_btn = gr.DownloadButton(label="Download Image", visible=False)
                        gal_status = gr.Markdown("")

            # ==============================================================
            # 6. FAVORITES
            # ==============================================================
            with gr.Tab("Favorites", id="tab_favorites"):
                with gr.Row():
                    fav_refresh_btn = gr.Button("Refresh Favorites")
                with gr.Row():
                    with gr.Column(scale=7):
                        init_favs = svc.gallery.get_gallery_records(favorites_only=True)
                        fav_grid = gr.Gallery(
                            label="Favorite Images",
                            value=svc.gallery.to_gradio_gallery(init_favs),
                            columns=4,
                            height=420,
                            object_fit="cover",
                        )
                    with gr.Column(scale=4):
                        fav_inspector = gr.Markdown("Select a favorite image to inspect, download, or regenerate.")
                        with gr.Row():
                            fav_unfav_btn = gr.Button("Remove from Favorites")
                            fav_regen_btn = gr.Button("Regenerate in Generator")
                        with gr.Row():
                            fav_prep_dl_btn = gr.Button("Prepare PNG Download")
                            fav_download_btn = gr.DownloadButton(label="Download Favorite", visible=False)
                        fav_status = gr.Markdown("")
                gr.Markdown("### Favorite Styles")
                fav_styles_md = gr.Markdown("")
                fav_apply_styles_btn = gr.Button("Load All Favorite Styles into Image Generator")

            # ==============================================================
            # 7. GENERATION HISTORY
            # ==============================================================
            with gr.Tab("Generation History", id="tab_history"):
                with gr.Row():
                    hist_search = gr.Textbox(label="Search History", placeholder="Search prompt or model...", scale=3)
                    hist_ar = gr.Dropdown(choices=["All", *SUPPORTED_ASPECT_RATIOS], value="All", label="Aspect Ratio", scale=1)
                    hist_status_filter = gr.Dropdown(choices=["All", "success", "failed"], value="All", label="Status", scale=1)
                    hist_refresh_btn = gr.Button("Refresh", scale=1)

                hist_table = gr.Dataframe(
                    headers=["ID", "Created (UTC)", "Prompt", "Styles", "Aspect Ratio", "Model", "Fav", "Status"],
                    datatype=["number", "str", "str", "str", "str", "str", "str", "str"],
                    value=svc.gallery.get_history_table(),
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    hist_selected_id = gr.Number(label="Selected Generation ID", precision=0, value=None)
                    hist_load_btn = gr.Button("Load into Generator", variant="primary")
                    hist_regen_btn = gr.Button("Regenerate ID")
                    hist_del_btn = gr.Button("Delete ID", variant="stop")
                    hist_clear_btn = gr.Button("Clear Non-Favorites")
                hist_action_status = gr.Markdown("")

            # ==============================================================
            # 8. SETTINGS
            # ==============================================================
            with gr.Tab("Settings", id="tab_settings"):
                gr.Markdown("### Gemini Model & Studio Configuration")
                with gr.Row():
                    set_image_model = gr.Dropdown(
                        choices=DEFAULT_IMAGE_MODELS,
                        value=initial_settings.get("image_model", "gemini-nano-banana-2.1"),
                        allow_custom_value=True,
                        label="Default Gemini Image Model",
                    )
                    set_text_model = gr.Dropdown(
                        choices=DEFAULT_TEXT_MODELS,
                        value=initial_settings.get("text_model", "gemini-3.5-flash-lite"),
                        allow_custom_value=True,
                        label="Default Gemini Text Enhancement Model",
                    )
                with gr.Row():
                    set_aspect_ratio = gr.Dropdown(
                        choices=list(SUPPORTED_ASPECT_RATIOS),
                        value=initial_settings.get("default_aspect_ratio", "1:1"),
                        label="Default Aspect Ratio",
                    )
                    set_output_format = gr.Dropdown(
                        choices=list(SUPPORTED_OUTPUT_FORMATS),
                        value=initial_settings.get("output_format", "PNG"),
                        label="Default Output Format",
                    )
                    set_auto_enhance = gr.Checkbox(
                        value=initial_settings.get("auto_enhance", "false").lower() == "true",
                        label="Auto-Enhance by Default",
                    )
                with gr.Row():
                    set_save_btn = gr.Button("Save Settings", variant="primary")
                    set_test_api_btn = gr.Button("Test Gemini API & Discover Image Models")
                set_status_md = gr.Markdown("")
                set_models_md = gr.Markdown("")

                gr.Markdown(
                    f"### Database & Persistent Storage\n"
                    f"- **SQLite Path:** `{svc.db.db_path}`\n"
                    f"- **Images Directory:** `{svc.db.images_dir}`\n"
                    f"- **Storage Note:** {svc.db.storage_note}\n"
                    f"- **Hugging Face Tip:** Enable Persistent Storage (`/data`) in your Space Settings so SQLite history, favorites, custom styles, and generated images survive container restarts."
                )

        # ==================================================================
        # HELPER FUNCTIONS & EVENT WIRING
        # ==================================================================
        def _format_fav_styles_markdown() -> str:
            fav_ids = svc.db.get_favorite_styles()
            if not fav_ids:
                return "_No favorite styles yet. Star styles inside the Style Explorer._"
            lines = []
            for sid in fav_ids:
                s = svc.style_explorer.get_style_by_id(sid)
                if s:
                    lines.append(f"- **{s['name']}** ({s['category']}): `{s['prompt_modifier']}`")
            return "\n".join(lines) if lines else "_No favorite styles yet._"

        def _refresh_dashboard():
            stats = svc.db.get_dashboard_stats()
            recs = svc.gallery.get_gallery_records(limit=6)
            return (
                _format_dashboard_kpis(svc),
                _build_dashboard_chart(stats),
                svc.gallery.to_gradio_gallery(recs),
            )

        def _refresh_gallery(search: str, ar: str):
            recs = svc.gallery.get_gallery_records(search=search, aspect_ratio=ar)
            return recs, svc.gallery.to_gradio_gallery(recs), None, "Select an image from the gallery to view metadata and actions."

        def _refresh_favorites():
            recs = svc.gallery.get_gallery_records(favorites_only=True)
            return (
                recs,
                svc.gallery.to_gradio_gallery(recs),
                None,
                "Select a favorite image to inspect, download, or regenerate.",
                _format_fav_styles_markdown(),
            )

        def _refresh_history(search: str, ar: str, status_val: str):
            return svc.gallery.get_history_table(search=search, aspect_ratio=ar, status=status_val)

        # --- Navigation shortcuts ---
        dash_go_gen_btn.click(lambda: gr.Tabs(selected="tab_generator"), outputs=[main_tabs])
        dash_go_styles_btn.click(lambda: gr.Tabs(selected="tab_styles"), outputs=[main_tabs])
        dash_go_enhancer_btn.click(lambda: gr.Tabs(selected="tab_enhancer"), outputs=[main_tabs])
        dash_refresh_btn.click(
            _refresh_dashboard,
            outputs=[dash_kpis, dash_chart, dash_recent_gallery],
        )

        # --- Image Generator events ---
        def _run_generation(
            prompt: str,
            neg: str,
            ar: str,
            variations: int,
            styles: list[str],
            model_name: str,
            auto_enh: bool,
            dl_fmt: str,
        ):
            try:
                res = svc.image_generator.generate(
                    prompt=prompt,
                    style_names=styles or [],
                    aspect_ratio=ar,
                    num_variations=int(variations),
                    negative_prompt=neg,
                    enhance_first=bool(auto_enh),
                    image_model=model_name,
                    output_format=dl_fmt,
                )
            except GeminiAPIError as exc:
                return (
                    [],
                    [],
                    None,
                    f"**Error:** {exc}",
                    "No image was generated.",
                    gr.DownloadButton(visible=False),
                    prompt,
                    styles or [],
                    ar,
                    neg,
                    _refresh_history("", "All", "All"),
                )

            records = res["records"]
            gal_items = svc.gallery.to_gradio_gallery(records)
            first_id = records[0]["id"] if records else None
            first_path = records[0]["file_path"] if records else None
            dl_btn = (
                gr.DownloadButton(label=f"Download #{first_id}", value=first_path, visible=True)
                if first_path
                else gr.DownloadButton(visible=False)
            )
            warn_txt = (" Warnings: " + " | ".join(res["warnings"])) if res.get("warnings") else ""
            status_msg = f"Generated **{len(records)}** image(s) using `{res['model']}`.{warn_txt}"
            inspector = svc.gallery.format_record_details(records[0] if records else None)
            return (
                gal_items,
                records,
                first_id,
                status_msg,
                inspector,
                dl_btn,
                prompt,
                styles or [],
                ar,
                neg,
                _refresh_history("", "All", "All"),
            )

        gen_btn.click(
            _run_generation,
            inputs=[gen_prompt, gen_negative, gen_aspect_ratio, gen_variations, gen_styles, gen_model, gen_auto_enhance, gen_dl_format],
            outputs=[
                gen_gallery,
                gen_output_records_state,
                selected_gen_id_state,
                gen_status,
                gen_inspector,
                gen_download_btn,
                last_prompt_state,
                last_styles_state,
                last_ar_state,
                last_neg_state,
                hist_table,
            ],
        )

        def _regenerate_last(
            prompt_now: str,
            neg_now: str,
            ar_now: str,
            styles_now: list[str],
            model_name: str,
            dl_fmt: str,
            last_p: str,
            last_s: list[str],
            last_ar: str,
            last_neg: str,
            num_vars: int,
        ):
            use_prompt = (last_p or prompt_now).strip()
            use_styles = last_s if last_p else (styles_now or [])
            use_ar = last_ar if last_p else ar_now
            use_neg = last_neg if last_p else neg_now
            return _run_generation(use_prompt, use_neg, use_ar, num_vars, use_styles, model_name, False, dl_fmt)

        gen_regen_btn.click(
            lambda p, n, ar, s, m, fmt, lp, ls, lar, lneg: _regenerate_last(p, n, ar, s, m, fmt, lp, ls, lar, lneg, 1),
            inputs=[gen_prompt, gen_negative, gen_aspect_ratio, gen_styles, gen_model, gen_dl_format, last_prompt_state, last_styles_state, last_ar_state, last_neg_state],
            outputs=[
                gen_gallery,
                gen_output_records_state,
                selected_gen_id_state,
                gen_status,
                gen_inspector,
                gen_download_btn,
                last_prompt_state,
                last_styles_state,
                last_ar_state,
                last_neg_state,
                hist_table,
            ],
        )

        gen_var_btn.click(
            lambda p, n, ar, s, m, fmt, lp, ls, lar, lneg: _regenerate_last(p, n, ar, s, m, fmt, lp, ls, lar, lneg, 3),
            inputs=[gen_prompt, gen_negative, gen_aspect_ratio, gen_styles, gen_model, gen_dl_format, last_prompt_state, last_styles_state, last_ar_state, last_neg_state],
            outputs=[
                gen_gallery,
                gen_output_records_state,
                selected_gen_id_state,
                gen_status,
                gen_inspector,
                gen_download_btn,
                last_prompt_state,
                last_styles_state,
                last_ar_state,
                last_neg_state,
                hist_table,
            ],
        )

        def _inline_enhance(prompt: str, styles: list[str]):
            try:
                res = svc.prompt_enhancer.enhance(original_prompt=prompt, selected_styles=styles or [])
                return res["enhanced_prompt"], f"Prompt enhanced with `{res['model']}` (subject preserved)."
            except GeminiAPIError as exc:
                return prompt, f"**Enhancement Error:** {exc}"

        gen_inline_enhance_btn.click(
            _inline_enhance,
            inputs=[gen_prompt, gen_styles],
            outputs=[gen_prompt, gen_status],
        )

        gen_fill_sample_btn.click(
            lambda: (
                "A glowing bioluminescent treehouse library suspended in a misty alpine forest at twilight",
                "blurry, watermark, low contrast, distorted text",
                "16:9",
                ["Fantasy Art", "Cinematic"],
                "Sample image generation data loaded.",
            ),
            outputs=[gen_prompt, gen_negative, gen_aspect_ratio, gen_styles, gen_status],
        )

        def _on_gen_gallery_select(records: list[dict[str, Any]], evt: gr.SelectData):
            if not records or evt.index >= len(records):
                return None, "Select a generated image.", gr.DownloadButton(visible=False)
            rec = records[evt.index]
            fresh = svc.db.get_generation(rec["id"]) or rec
            return (
                fresh["id"],
                svc.gallery.format_record_details(fresh),
                gr.DownloadButton(label=f"Download #{fresh['id']}", value=fresh["file_path"], visible=True),
            )

        gen_gallery.select(
            _on_gen_gallery_select,
            inputs=[gen_output_records_state],
            outputs=[selected_gen_id_state, gen_inspector, gen_download_btn],
        )

        def _toggle_gen_favorite(gen_id: int | None):
            if not gen_id:
                return "Generate or select an image first.", "No image selected."
            new_state = svc.db.toggle_favorite_image(int(gen_id))
            rec = svc.db.get_generation(int(gen_id))
            badge = "Added to Favorites ★" if new_state else "Removed from Favorites"
            return badge, svc.gallery.format_record_details(rec)

        gen_fav_btn.click(
            _toggle_gen_favorite,
            inputs=[selected_gen_id_state],
            outputs=[gen_status, gen_inspector],
        )

        def _prepare_gen_download(gen_id: int | None, fmt: str):
            if not gen_id:
                return "Select an image before downloading.", gr.DownloadButton(visible=False)
            try:
                path = svc.gallery.prepare_download(int(gen_id), target_format=fmt)
                return f"Prepared {fmt} download for #{gen_id}.", gr.DownloadButton(
                    label=f"Download #{gen_id} ({fmt})", value=path, visible=True
                )
            except Exception as exc:
                return f"**Download Error:** {exc}", gr.DownloadButton(visible=False)

        gen_prepare_dl_btn.click(
            _prepare_gen_download,
            inputs=[selected_gen_id_state, gen_dl_format],
            outputs=[gen_status, gen_download_btn],
        )

        def _apply_combo_in_generator(combo_name: str | None):
            if not combo_name:
                return gr.update()
            names = svc.style_explorer.load_combination_names(combo_name)
            return names

        gen_combo_picker.change(
            _apply_combo_in_generator,
            inputs=[gen_combo_picker],
            outputs=[gen_styles],
        )

        # --- Style Explorer events ---
        def _filter_style_explorer(search: str, category: str, only_fav: bool, only_rec: bool, only_cust: bool):
            styles = svc.style_explorer.filter_styles(
                search=search,
                category=category,
                only_favorites=only_fav,
                only_recent=only_rec,
                only_custom=only_cust,
            )
            return (
                styles,
                svc.style_explorer.build_gallery_items(styles),
                f"Showing **{len(styles)}** styles",
            )

        for trigger in (style_search.change, style_category.change, style_only_fav.change, style_only_recent.change, style_only_custom.change):
            trigger(
                _filter_style_explorer,
                inputs=[style_search, style_category, style_only_fav, style_only_recent, style_only_custom],
                outputs=[explorer_styles_state, style_gallery, style_count_md],
            )

        def _format_style_inspector(style: dict[str, Any] | None) -> str:
            if not style:
                return "Click any style card in the gallery to inspect its prompt modifiers and tags."
            favs = set(svc.db.get_favorite_styles())
            star = "★ Favorited" if style["style_id"] in favs else "Not Favorited"
            custom_badge = "Custom Style" if style.get("is_custom") else "Built-in Style"
            tags = ", ".join(style.get("tags", [])) or "none"
            return (
                f"### {style['name']}\n"
                f"- **Category:** {style['category']}\n"
                f"- **Type:** {custom_badge} | **Status:** {star}\n"
                f"- **Description:** {style['description']}\n"
                f"- **Prompt Modifier:** `{style['prompt_modifier']}`\n"
                f"- **Tags:** {tags}"
            )

        def _on_style_select(styles_list: list[dict[str, Any]], evt: gr.SelectData):
            current = styles_list or svc.style_explorer.filter_styles()
            if evt.index >= len(current):
                return None, "Style selection out of range."
            style = current[evt.index]
            return style["style_id"], _format_style_inspector(style)

        style_gallery.select(
            _on_style_select,
            inputs=[explorer_styles_state],
            outputs=[explorer_focused_style_id_state, style_inspector_md],
        )

        def _add_focused_style_to_tray(style_id: str | None, current_tray: list[str]):
            if not style_id:
                return current_tray or [], "Select a style card first."
            style = svc.style_explorer.get_style_by_id(style_id)
            if not style:
                return current_tray or [], "Style not found."
            updated = list(current_tray or [])
            if style["name"] not in updated:
                updated.append(style["name"])
            return updated, f"Added **{style['name']}** to active tray."

        style_add_sel_btn.click(
            _add_focused_style_to_tray,
            inputs=[explorer_focused_style_id_state, style_tray],
            outputs=[style_tray, style_action_status],
        )

        def _toggle_fav_style(style_id: str | None, search: str, cat: str, of: bool, orec: bool, oc: bool):
            if not style_id:
                return "Select a style card first.", gr.update(), gr.update(), gr.update(), _format_fav_styles_markdown()
            new_state = svc.db.toggle_favorite_style(style_id)
            style = svc.style_explorer.get_style_by_id(style_id)
            styles, gal_items, count_txt = _filter_style_explorer(search, cat, of, orec, oc)
            msg = f"{'★ Added' if new_state else 'Removed'} **{style['name'] if style else style_id}** in favorite styles."
            return msg, styles, gal_items, _format_style_inspector(style), _format_fav_styles_markdown()

        style_fav_btn.click(
            _toggle_fav_style,
            inputs=[explorer_focused_style_id_state, style_search, style_category, style_only_fav, style_only_recent, style_only_custom],
            outputs=[style_action_status, explorer_styles_state, style_gallery, style_inspector_md, fav_styles_md],
        )

        def _delete_custom_style(style_id: str | None, search: str, cat: str, of: bool, orec: bool, oc: bool):
            if not style_id:
                return "Select a custom style first.", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            style = svc.style_explorer.get_style_by_id(style_id)
            if not style or not style.get("is_custom"):
                return "Only user-created custom styles can be deleted.", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            svc.db.delete_custom_style(style_id)
            styles, gal_items, count_txt = _filter_style_explorer(search, cat, of, orec, oc)
            names = svc.style_explorer.get_style_names()
            return (
                f"Deleted custom style **{style['name']}**.",
                styles,
                gal_items,
                "Select a style card.",
                gr.Dropdown(choices=names),
                gr.Dropdown(choices=names),
            )

        style_del_custom_btn.click(
            _delete_custom_style,
            inputs=[explorer_focused_style_id_state, style_search, style_category, style_only_fav, style_only_recent, style_only_custom],
            outputs=[style_action_status, explorer_styles_state, style_gallery, style_inspector_md, style_tray, gen_styles],
        )

        def _apply_tray_to_generator(selected_names: list[str]):
            _, resolved = svc.style_explorer.compose_style_prompt(selected_names or [])
            svc.db.set_selected_styles([s["style_id"] for s in resolved])
            return selected_names or [], gr.Tabs(selected="tab_generator"), f"Applied {len(resolved)} style(s) to Image Generator."

        style_apply_gen_btn.click(
            _apply_tray_to_generator,
            inputs=[style_tray],
            outputs=[gen_styles, main_tabs, gen_status],
        )

        def _save_style_combo(combo_name: str, selected_names: list[str]):
            try:
                saved = svc.style_explorer.save_combination(combo_name, selected_names or [])
                combos = [c["name"] for c in svc.db.list_style_combinations()]
                return f"Saved combination **{saved}**.", gr.Dropdown(choices=combos, value=saved)
            except ValueError as exc:
                return f"**Error:** {exc}", gr.update()

        save_combo_btn.click(
            _save_style_combo,
            inputs=[combo_name_input, style_tray],
            outputs=[style_action_status, gen_combo_picker],
        )

        def _create_custom_style(
            name: str,
            cat: str,
            desc: str,
            mod: str,
            tags: str,
            p_col: str,
            a_col: str,
            tray: list[str],
            search: str,
            f_cat: str,
            of: bool,
            orec: bool,
            oc: bool,
        ):
            try:
                created = svc.style_explorer.create_custom_style(
                    name=name,
                    category=cat,
                    description=desc,
                    prompt_modifier=mod,
                    tags_csv=tags,
                    primary_color=p_col,
                    accent_color=a_col,
                )
            except ValueError as exc:
                return (
                    f"**Error:** {exc}",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            all_names = svc.style_explorer.get_style_names()
            updated_tray = list(tray or [])
            if created.get("name") and created["name"] not in updated_tray:
                updated_tray.append(created["name"])
            styles, gal_items, count_txt = _filter_style_explorer(search, f_cat, of, orec, oc)
            return (
                f"Created custom style **{created['name']}**.",
                styles,
                gal_items,
                count_txt,
                gr.Dropdown(choices=all_names, value=updated_tray),
                gr.Dropdown(choices=all_names),
                gr.Dropdown(choices=all_names),
                "",
            )

        cs_create_btn.click(
            _create_custom_style,
            inputs=[
                cs_name,
                cs_category,
                cs_desc,
                cs_modifier,
                cs_tags,
                cs_primary,
                cs_accent,
                style_tray,
                style_search,
                style_category,
                style_only_fav,
                style_only_recent,
                style_only_custom,
            ],
            outputs=[
                style_action_status,
                explorer_styles_state,
                style_gallery,
                style_count_md,
                style_tray,
                gen_styles,
                enh_styles,
                cs_name,
            ],
        )

        cs_fill_sample_btn.click(
            lambda: (
                "Bioluminescent Cyan Ink",
                "Creative & Experimental",
                "Luminous cyan ink washes with fine botanical linework over dark paper.",
                "bioluminescent cyan ink washes, glowing botanical veins, deep obsidian textured paper",
                "glowing, ink, botanical, cyan",
                "#06B6D4",
                "#8B5CF6",
                "Sample custom style fields filled.",
            ),
            outputs=[cs_name, cs_category, cs_desc, cs_modifier, cs_tags, cs_primary, cs_accent, style_action_status],
        )

        # --- Prompt Enhancer events ---
        def _run_prompt_enhancer(prompt: str, styles: list[str], focus: str):
            try:
                res = svc.prompt_enhancer.enhance(
                    original_prompt=prompt,
                    selected_styles=styles or [],
                    focus=focus,
                )
            except GeminiAPIError as exc:
                return (
                    prompt,
                    "",
                    "**Visual Details:** —",
                    "**Composition & Lighting:** —",
                    "**Camera & Environment:** —",
                    f"**Error:** {exc}",
                )
            return (
                res["original_prompt"],
                res["enhanced_prompt"],
                f"**Visual Details:**\n{res.get('visual_details') or '—'}",
                f"**Composition & Lighting:**\n{res.get('composition_and_lighting') or '—'}",
                f"**Camera & Environment:**\n{res.get('camera_and_environment') or '—'}",
                f"Enhanced successfully via `{res['model']}`. {res.get('preserved_subject_note', '')}",
            )

        enh_run_btn.click(
            _run_prompt_enhancer,
            inputs=[enh_input, enh_styles, enh_focus],
            outputs=[
                enh_original_display,
                enh_enhanced_display,
                enh_visual_md,
                enh_lighting_md,
                enh_camera_md,
                enh_status,
            ],
        )

        enh_fill_sample_btn.click(
            lambda: (
                "A weathered coastal lighthouse standing on jagged basalt cliffs during a dramatic Atlantic storm",
                ["Cinematic", "Moody Aesthetic"],
                "Cinematic & Lighting",
                "Sample prompt enhancer data loaded.",
            ),
            outputs=[enh_input, enh_styles, enh_focus, enh_status],
        )

        def _send_enhanced_to_generator(enhanced_text: str, original_text: str, styles: list[str]):
            chosen = (enhanced_text or original_text).strip()
            return chosen, styles or [], gr.Tabs(selected="tab_generator"), "Loaded enhanced prompt into Image Generator."

        enh_send_btn.click(
            _send_enhanced_to_generator,
            inputs=[enh_enhanced_display, enh_input, enh_styles],
            outputs=[gen_prompt, gen_styles, main_tabs, gen_status],
        )

        # --- Image Gallery events ---
        gal_refresh_btn.click(
            _refresh_gallery,
            inputs=[gal_search, gal_ar_filter],
            outputs=[gallery_records_state, gal_grid, gallery_selected_id_state, gal_inspector],
        )
        gal_search.change(
            _refresh_gallery,
            inputs=[gal_search, gal_ar_filter],
            outputs=[gallery_records_state, gal_grid, gallery_selected_id_state, gal_inspector],
        )
        gal_ar_filter.change(
            _refresh_gallery,
            inputs=[gal_search, gal_ar_filter],
            outputs=[gallery_records_state, gal_grid, gallery_selected_id_state, gal_inspector],
        )

        def _on_gal_select(records: list[dict[str, Any]], evt: gr.SelectData):
            current = records or svc.gallery.get_gallery_records()
            if evt.index >= len(current):
                return None, "Selection out of range.", gr.DownloadButton(visible=False)
            rec = svc.db.get_generation(current[evt.index]["id"]) or current[evt.index]
            return (
                rec["id"],
                svc.gallery.format_record_details(rec),
                gr.DownloadButton(label=f"Download #{rec['id']}", value=rec["file_path"], visible=True),
            )

        gal_grid.select(
            _on_gal_select,
            inputs=[gallery_records_state],
            outputs=[gallery_selected_id_state, gal_inspector, gal_download_btn],
        )

        def _gal_toggle_fav(gen_id: int | None, search: str, ar: str):
            if not gen_id:
                return "Select an image first.", gr.update(), gr.update(), gr.update()
            new_val = svc.db.toggle_favorite_image(int(gen_id))
            rec = svc.db.get_generation(int(gen_id))
            recs = svc.gallery.get_gallery_records(search=search, aspect_ratio=ar)
            return (
                f"{'★ Favorited' if new_val else 'Removed favorite'} #{gen_id}.",
                recs,
                svc.gallery.to_gradio_gallery(recs),
                svc.gallery.format_record_details(rec),
            )

        gal_fav_btn.click(
            _gal_toggle_fav,
            inputs=[gallery_selected_id_state, gal_search, gal_ar_filter],
            outputs=[gal_status, gallery_records_state, gal_grid, gal_inspector],
        )

        def _gal_delete(gen_id: int | None, search: str, ar: str):
            if not gen_id:
                return "Select an image to delete.", gr.update(), gr.update(), None, gr.update()
            svc.db.delete_generation(int(gen_id), delete_file=True)
            recs = svc.gallery.get_gallery_records(search=search, aspect_ratio=ar)
            return (
                f"Deleted generation #{gen_id}.",
                recs,
                svc.gallery.to_gradio_gallery(recs),
                None,
                "Image deleted.",
            )

        gal_del_btn.click(
            _gal_delete,
            inputs=[gallery_selected_id_state, gal_search, gal_ar_filter],
            outputs=[gal_status, gallery_records_state, gal_grid, gallery_selected_id_state, gal_inspector],
        )

        def _gal_regen(gen_id: int | None, num_vars: int):
            if not gen_id:
                return gr.update(), gr.update(), gr.update(), "Select an image first.", gr.update(), gr.update(), gr.update()
            try:
                res = svc.image_generator.regenerate_from_id(int(gen_id), num_variations=num_vars)
            except GeminiAPIError as exc:
                return gr.update(), gr.update(), gr.update(), f"**Error:** {exc}", gr.update(), gr.update(), gr.Tabs(selected="tab_generator")
            records = res["records"]
            first = records[0] if records else None
            return (
                svc.gallery.to_gradio_gallery(records),
                records,
                first["id"] if first else None,
                f"Generated {len(records)} new image(s) from #{gen_id}.",
                svc.gallery.format_record_details(first),
                gr.DownloadButton(label=f"Download #{first['id']}", value=first["file_path"], visible=True) if first else gr.DownloadButton(visible=False),
                gr.Tabs(selected="tab_generator"),
            )

        gal_regen_btn.click(
            lambda gid: _gal_regen(gid, 1),
            inputs=[gallery_selected_id_state],
            outputs=[gen_gallery, gen_output_records_state, selected_gen_id_state, gen_status, gen_inspector, gen_download_btn, main_tabs],
        )
        gal_var_btn.click(
            lambda gid: _gal_regen(gid, 3),
            inputs=[gallery_selected_id_state],
            outputs=[gen_gallery, gen_output_records_state, selected_gen_id_state, gen_status, gen_inspector, gen_download_btn, main_tabs],
        )

        gal_prep_dl_btn.click(
            _prepare_gen_download,
            inputs=[gallery_selected_id_state, gal_dl_fmt],
            outputs=[gal_status, gal_download_btn],
        )

        # --- Favorites events ---
        fav_refresh_btn.click(
            _refresh_favorites,
            outputs=[fav_records_state, fav_grid, fav_selected_id_state, fav_inspector, fav_styles_md],
        )

        def _on_fav_select(records: list[dict[str, Any]], evt: gr.SelectData):
            current = records or svc.gallery.get_gallery_records(favorites_only=True)
            if evt.index >= len(current):
                return None, "Selection out of range.", gr.DownloadButton(visible=False)
            rec = svc.db.get_generation(current[evt.index]["id"]) or current[evt.index]
            return (
                rec["id"],
                svc.gallery.format_record_details(rec),
                gr.DownloadButton(label=f"Download #{rec['id']}", value=rec["file_path"], visible=True),
            )

        fav_grid.select(
            _on_fav_select,
            inputs=[fav_records_state],
            outputs=[fav_selected_id_state, fav_inspector, fav_download_btn],
        )

        def _remove_favorite_img(gen_id: int | None):
            if not gen_id:
                return "Select a favorite image first.", gr.update(), gr.update(), None, gr.update()
            svc.db.set_favorite_image(int(gen_id), False)
            recs = svc.gallery.get_gallery_records(favorites_only=True)
            return (
                f"Removed #{gen_id} from Favorites.",
                recs,
                svc.gallery.to_gradio_gallery(recs),
                None,
                "Select a favorite image.",
            )

        fav_unfav_btn.click(
            _remove_favorite_img,
            inputs=[fav_selected_id_state],
            outputs=[fav_status, fav_records_state, fav_grid, fav_selected_id_state, fav_inspector],
        )

        fav_regen_btn.click(
            lambda gid: _gal_regen(gid, 1),
            inputs=[fav_selected_id_state],
            outputs=[gen_gallery, gen_output_records_state, selected_gen_id_state, gen_status, gen_inspector, gen_download_btn, main_tabs],
        )

        fav_prep_dl_btn.click(
            lambda gid: _prepare_gen_download(gid, "PNG"),
            inputs=[fav_selected_id_state],
            outputs=[fav_status, fav_download_btn],
        )

        def _load_fav_styles_to_gen():
            fav_ids = svc.db.get_favorite_styles()
            names = [s["name"] for sid in fav_ids if (s := svc.style_explorer.get_style_by_id(sid)) is not None]
            return names, gr.Tabs(selected="tab_generator"), f"Loaded {len(names)} favorite style(s)."

        fav_apply_styles_btn.click(
            _load_fav_styles_to_gen,
            outputs=[gen_styles, main_tabs, gen_status],
        )

        # --- History events ---
        hist_refresh_btn.click(
            _refresh_history,
            inputs=[hist_search, hist_ar, hist_status_filter],
            outputs=[hist_table],
        )
        for trig in (hist_search.change, hist_ar.change, hist_status_filter.change):
            trig(_refresh_history, inputs=[hist_search, hist_ar, hist_status_filter], outputs=[hist_table])

        def _on_hist_table_select(table_data, evt: gr.SelectData):
            try:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                if hasattr(table_data, "iloc"):
                    return int(table_data.iloc[row_idx, 0])
                return int(table_data[row_idx][0])
            except Exception:
                return None

        hist_table.select(_on_hist_table_select, inputs=[hist_table], outputs=[hist_selected_id])

        def _load_history_into_gen(gen_id: float | int | None):
            if not gen_id:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), "Select or enter a Generation ID."
            rec = svc.db.get_generation(int(gen_id))
            if not rec:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), f"Generation #{int(gen_id)} not found."
            return (
                rec["prompt"],
                rec.get("negative_prompt", ""),
                rec.get("aspect_ratio", "1:1"),
                rec.get("styles", []),
                gr.Tabs(selected="tab_generator"),
                f"Loaded Generation #{rec['id']} into Image Generator.",
            )

        hist_load_btn.click(
            _load_history_into_gen,
            inputs=[hist_selected_id],
            outputs=[gen_prompt, gen_negative, gen_aspect_ratio, gen_styles, main_tabs, gen_status],
        )

        hist_regen_btn.click(
            lambda gid: _gal_regen(int(gid) if gid else None, 1),
            inputs=[hist_selected_id],
            outputs=[gen_gallery, gen_output_records_state, selected_gen_id_state, gen_status, gen_inspector, gen_download_btn, main_tabs],
        )

        def _delete_history_id(gen_id: float | int | None, search: str, ar: str, st: str):
            if not gen_id:
                return gr.update(), "Select or enter a Generation ID to delete."
            deleted = svc.db.delete_generation(int(gen_id), delete_file=True)
            msg = f"Deleted generation #{int(gen_id)}." if deleted else f"Generation #{int(gen_id)} not found."
            return _refresh_history(search, ar, st), msg

        hist_del_btn.click(
            _delete_history_id,
            inputs=[hist_selected_id, hist_search, hist_ar, hist_status_filter],
            outputs=[hist_table, hist_action_status],
        )

        def _clear_non_fav_history(search: str, ar: str, st: str):
            removed = svc.db.clear_history(keep_favorites=True)
            return _refresh_history(search, ar, st), f"Cleared {removed} non-favorite history record(s)."

        hist_clear_btn.click(
            _clear_non_fav_history,
            inputs=[hist_search, hist_ar, hist_status_filter],
            outputs=[hist_table, hist_action_status],
        )

        # --- Settings events ---
        def _save_settings(img_model: str, txt_model: str, ar: str, fmt: str, auto_enh: bool):
            svc.db.update_settings(
                {
                    "image_model": img_model.strip(),
                    "text_model": txt_model.strip(),
                    "default_aspect_ratio": ar,
                    "output_format": fmt,
                    "auto_enhance": "true" if auto_enh else "false",
                }
            )
            return (
                f"Settings saved. Active image model: `{img_model.strip()}` | Text model: `{txt_model.strip()}`.",
                gr.Dropdown(value=img_model.strip()),
                ar,
                fmt,
                auto_enh,
            )

        set_save_btn.click(
            _save_settings,
            inputs=[set_image_model, set_text_model, set_aspect_ratio, set_output_format, set_auto_enhance],
            outputs=[set_status_md, gen_model, gen_aspect_ratio, gen_dl_format, gen_auto_enhance],
        )

        def _test_api_and_discover():
            try:
                res = svc.gemini.test_connection()
            except GeminiAPIError as exc:
                return f"**API Check Failed:** {exc}", "", gr.update(), gr.update(), gr.update()

            img_choices = sorted(set([*DEFAULT_IMAGE_MODELS, *res["image_models"]]))
            txt_choices = sorted(set([*DEFAULT_TEXT_MODELS, *res["text_models"]]))
            models_md = (
                f"**Discovered Image-Capable Models:** {', '.join(f'`{m}`' for m in res['image_models']) or 'None reported'}\n\n"
                f"**Discovered Text Models:** {', '.join(f'`{m}`' for m in res['text_models'][:12]) or 'None reported'}"
            )
            return (
                f"**Connection Verified:** {res['message']}",
                models_md,
                gr.Dropdown(choices=img_choices),
                gr.Dropdown(choices=img_choices),
                gr.Dropdown(choices=txt_choices),
            )

        set_test_api_btn.click(
            _test_api_and_discover,
            outputs=[set_status_md, set_models_md, set_image_model, gen_model, set_text_model],
        )

        demo.load(
            lambda: _format_fav_styles_markdown(),
            outputs=[fav_styles_md],
        )

    return demo, svc


def launch_app() -> None:
    """Create and launch the Gradio application cleanly across Gradio 5 & 6."""
    demo, _ = create_app()
    launch_kwargs: dict[str, Any] = {
        "server_name": os.getenv("GRADIO_SERVER_NAME") or "0.0.0.0",
        "server_port": int(os.getenv("GRADIO_SERVER_PORT") or "7860"),
    }
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "theme" not in blocks_sig.parameters:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate")
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_app()
