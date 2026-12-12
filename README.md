---
title: AI Image Generation Studio
emoji: 🎨
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# AI Image Generation Studio

An independent, production-ready AI Image Generation Studio built with **Python 3.11+**, the **official Google Gen AI Python SDK (`google-genai`)**, **Gradio 6**, **Pillow**, **Plotly**, and **SQLite**.

> **Note:** This is a standalone application. It is separate from the AI Prompt Score Tester and AI Marketing A/B Testing Platform.

---

## Features

- **Text-to-Image Generation**
  - Generate images using configurable Gemini image-capable models (`gemini-nano-banana-2.1`, `gemini-3.1-flash-lite-image`, `gemini-2.5-flash-image`) via `generateContent` with `response_modalities=["IMAGE"]`. *(Note: Google AI Studio requires a Paid Tier / billing enabled for image generation, while text/prompt enhancement works on the Free Tier.)*
  - Supports **5 aspect ratios**: `1:1`, `16:9`, `9:16`, `4:3`, and `3:4`.
  - Generate **1 to 4 variations**, **Regenerate**, download in **PNG / JPEG / WEBP**, and mark **Favorites**.
  - Graceful API error handling — never fabricates placeholder images on failure.
- **Gemini Prompt Enhancement**
  - Enriches user prompts using Gemini text models with concrete visual details, composition & lighting, and camera & environment cues while preserving the original subject.
  - Displays side-by-side original vs. enhanced prompts and sends directly to the generator.
- **Image Style Explorer (10 Categories, 155 Built-In Styles + Custom Styles)**
  - Searchable library across all 10 categories: *Realistic & Photography*, *3D & CGI*, *Illustration & Painting*, *Cartoon & Animation*, *Fantasy & Sci-Fi*, *Graphic Design & Digital Art*, *Traditional & Cultural Art*, *Creative & Experimental*, *Material & Texture Styles*, and *Special Visual Styles*.
  - Visual preview card gallery, multi-style selection, saved style combinations, favorite styles, recently used styles, and custom style creation.
- **SaaS Workspace UI (8 Tabs)**
  - **Dashboard**, **Image Generator**, **Style Explorer**, **Prompt Enhancer**, **Image Gallery**, **Favorites**, **Generation History**, and **Settings** (including live Gemini model discovery).

---

## Project Structure

```text
ai-image-generation-studio/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── modules/
│   ├── __init__.py
│   ├── image_generator.py
│   ├── style_explorer.py
│   ├── prompt_enhancer.py
│   └── gallery.py
├── services/
│   ├── __init__.py
│   ├── gemini_client.py
│   └── image_service.py
├── database/
│   ├── __init__.py
│   └── db.py
├── assets/
│   └── .gitkeep
└── tests/
    ├── __init__.py
    ├── test_app_startup.py
    ├── test_db.py
    ├── test_gemini_client.py
    ├── test_image_generator.py
    ├── test_image_service.py
    ├── test_prompt_enhancer.py
    └── test_style_explorer.py
```

---

## Local Installation & Running

### 1. Prerequisites
- Python **3.11+**
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 2. Setup Virtual Environment & Dependencies
```bash
cd ai-image-generation-studio
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_IMAGE_MODEL=gemini-2.5-flash-image
GEMINI_TEXT_MODEL=gemini-2.5-flash
```

### 4. Launch Locally
```bash
python app.py
```
Open `http://localhost:7860` in your browser, then go to **Settings → Test Gemini API & Discover Image Models** to verify which image-capable models are active on your API key.

---

## Testing

Run the full `pytest` suite:
```bash
pytest tests -v
```
Tests verify:
- Application startup & dependency container wiring
- Gemini API key validation, model discovery, `generate_content` / `generate_images` calls, and error handling
- Prompt enhancement JSON parsing & subject preservation
- All 10 style categories & 155 styles, search/filtering, custom styles, and combinations
- Image generation, variations, regeneration, and failure logging without fake images
- Pillow PNG/JPEG/WEBP saving & download format conversion
- Parameterized SQLite CRUD, favorites, history clearing, settings, and storage resolution

---

## Persistent Storage & Hugging Face Ephemeral Disk

By default, Hugging Face Spaces free tier containers use **ephemeral storage** — restarting or rebuilding the Space resets local files (including `data/studio.db` and `data/generated_images/`).

`database/db.py` automatically checks for Hugging Face Persistent Storage at `/data`:
- If `/data` is mounted and writable, SQLite and generated images are stored in `/data/ai-image-generation-studio/`.
- Otherwise, data is saved locally under `./data/` (or `STORAGE_DIR` if set).
- To keep your gallery and history permanently on Hugging Face Spaces, attach **Persistent Storage** in your Space **Settings → Storage**.

---

## GitHub Deployment Preparation

Target repository: `https://github.com/Thrilokko228/ai-image-generation-studio`

1. Create an empty repository named `ai-image-generation-studio` under `https://github.com/Thrilokko228`.
2. Initialize Git, commit, and push from inside `ai-image-generation-studio/`:
```bash
cd ai-image-generation-studio
git init
git branch -M main
git add .
git commit -m "Initial commit: AI Image Generation Studio"
git remote add origin https://github.com/Thrilokko228/ai-image-generation-studio.git
git push -u origin main
```

---

## Hugging Face Spaces Deployment Guide

Target Space: `https://huggingface.co/spaces/thrilokkotapati/ai-image-generation-studio`

1. Go to `https://huggingface.co/thrilokkotapati` → **New Space**.
2. Set:
   - **Space name:** `ai-image-generation-studio`
   - **SDK:** `Gradio`
   - **Visibility:** Public or Private
3. Verify `README.md` YAML metadata at the top of the repo matches:
   - `sdk: gradio`
   - `sdk_version: 6.33.0`
   - `app_file: app.py`
4. Push this repository to your Hugging Face Space remote:
```bash
git remote add hf https://huggingface.co/spaces/thrilokkotapati/ai-image-generation-studio
git push hf main
```
5. Add your API key in **Space Settings → Variables and secrets → New secret**:
   - **Name:** `GEMINI_API_KEY`
   - **Value:** *(your Google AI Studio API key)*
6. *(Optional)* Add Space Variables:
   - `GEMINI_IMAGE_MODEL` = `gemini-2.5-flash-image`
   - `GEMINI_TEXT_MODEL` = `gemini-2.5-flash`
7. Wait for the Space build to reach **Running**, then test via **Settings → Test Gemini API & Discover Image Models**.

---

## Troubleshooting

- **`GEMINI_API_KEY is not configured`**: Ensure `.env` exists locally or `GEMINI_API_KEY` is added under Hugging Face **Space Secrets** (not public Variables).
- **Model not found / unsupported image generation**: Open **Settings → Test Gemini API & Discover Image Models** to inspect models enabled for your key and update `Default Gemini Image Model`.
- **Quota / Rate Limit (429)**: Reduce variations count from 3–4 to 1, or switch to a lighter image model such as `gemini-2.5-flash-image` or `gemini-3.1-flash-lite-image`.
- **Gradio theme/CSS errors**: Ensure `gradio>=6.0.0,<7.0.0` is installed (`app.py` automatically detects Gradio 5 vs. Gradio 6 `Blocks`/`launch` signatures).


## Free image generation (no Google billing required)

The default image-generation provider is **Pollinations Classic**. It requires no API key or signup and is rate-limited by the provider (currently one image request per IP at least 45 seconds apart). Classic outputs are JPEG and include a small Pollinations logo. The provider is best-effort and has no uptime guarantee, so generation can occasionally be unavailable.

Google Gemini image models remain available as optional paid/billing-enabled choices. Gemini prompt enhancement remains a separate feature and still uses your Gemini API key. The studio does not silently switch to a paid provider, and it never creates fake placeholder images when a provider fails.

Select **pollinations-classic** in Settings for free generation. For one-click use on a fresh installation, it is also the default model.
