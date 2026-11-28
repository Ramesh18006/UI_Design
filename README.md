# PenPix — Sketch to Solid UI

**Live Website:** [https://penpix-xxku.onrender.com](https://penpix-xxku.onrender.com)

PenPix is a Human-AI Interaction (HAI) web application that converts hand-drawn paper UI sketches into live interactive HTML + Tailwind CSS pages, rendered UI design images, and downloadable project bundles.

---

## Overview

Hand-drawn wireframes on notebook paper are fast to sketch, but converting them into clean frontend code takes time. PenPix automates this workflow using a multi-stage computer vision and multimodal OCR pipeline:

1. **Auto-Orientation (`auto_orient_sketch`)**: Corrects EXIF metadata and automatically detects sideways phone photos of sketches, rotating them upright before processing.
2. **UI Component Detection**:
   - **Local Mode (`YOLOv8 Nano`)**: Detects bounding boxes across 6 UI classes (`button`, `heading`, `text`, `image`, `input`, `card`).
   - **Cloud Lite Mode (`CLOUD_LITE=1` on Render)**: Uses fast Gemini Vision detection to stay lightweight within Render Free Tier's 512 MB RAM limit.
3. **Dual OCR Engine (`Gemini Vision` + `Local EasyOCR`)**:
   - **Auto Mode**: Uses Gemini Flash Lite Vision to read handwritten words inside detected boxes and recover any missed UI elements.
   - **Offline Fallback**: Automatically falls back to local EasyOCR (with full-page text recovery) when running locally without API access.
4. **Code Generation & UI Rendering**: Generates clean, commented HTML5 + Tailwind CSS code and renders a `1280x820` preview image (`ui_design.png`) via headless Chrome/Edge locally.
5. **Cloud Persistence & Export**: Stores registered user accounts and past conversion records in Neon PostgreSQL (with automatic local SQLite fallback) and exports `index.html`, `README.txt`, and `ui_design.png` (when available) as a single `.zip` file.

---

## Features

- **Registered User Access**: Email/Password registration and login (`/register`, `/login`) plus Google OAuth 2.0 (`/login/google`).
- **Cloud & Local Storage (`db.py`)**: Automatically connects to Neon PostgreSQL when `DATABASE_URL` is configured, and falls back seamlessly to local SQLite (`data/penpix_users.db`) if unreachable.
- **Past Records Sidebar**: Saves each user's generated UI designs and code in Neon PostgreSQL so history persists across cloud restarts, with live search and instant reload.
- **Interactive Workspace**: Drag-and-drop sketch upload, upload cancelation, configurable YOLO confidence threshold (`0.10` - `0.80`), OCR mode selector, dark dot-grid interface with subtle cursor glow, and wireframe drawing transition screen.
- **Unified Result View & Export**: Displays the live interactive UI directly on the results page alongside readable HTML/Tailwind code, one-click Copy, and `.zip` download.

---

## Project Structure

```text
UI_Design/
|-- app.py                          # Flask web server & request pipeline
|-- db.py                           # Neon PostgreSQL + SQLite database layer
|-- step1_inspect_dataset.py        # Dataset inspection & tag analysis
|-- step2_annotate_sketches.py      # 6-class UI bounding box annotation builder
|-- step3_prepare_yolo_dataset.py   # Dataset split + ruled-paper augmentations
|-- step4_train_model.py            # YOLOv8 Nano training with camera augmentations
|-- step4_verify_model.py           # Test evaluation & single-image verification CLI
|-- step5_sketch_to_ui.py           # Hybrid YOLO + Dual OCR + CLOUD_LITE HTML engine
|-- download_roboflow_dataset.py    # WireframesMerged dataset helper
|-- requirements-render.txt         # Lightweight dependencies for Render Free Tier
|-- render.yaml                     # Render Web Service configuration
|-- requirements.txt                # Full dependencies (including PyTorch & EasyOCR)
|-- Dockerfile                      # Optional Docker image configuration
|-- templates/
|   |-- base.html                   # Base HTML shell & asset includes
|   |-- auth.html                   # Sign In / Create Account / Google Login page
|   |-- home.html                   # Sketch upload workspace & Past Records sidebar
|   |-- loading.html                # Wireframe drawing loading transition
|   `-- results.html                # Live interactive UI, HTML code & ZIP export
|-- static/
|   |-- css/style.css               # Dark mode styles, single-accent buttons & grid glow
|   |-- js/main.js                  # Upload preview, cancelation, search, copy & glow JS
|   `-- images/
|       |-- logo.jpg                # PenPix brand logo
|       `-- favicon.png             # PenPix browser icon
`-- data/                           # Trained weights, session outputs & local fallback DB
```

---

## Model Training Summary

- **Dataset Split**: `1,135` training images, `190` validation images, and `186` unseen test images (`1,511` total images across 6 classes).
- **Architecture**: YOLOv8 Nano (`yolov8n.pt`) trained for 45 epochs at `640px` image size with perspective, rotation, hue/saturation, and brightness augmentations tailored to pen-on-paper photos.
- **Metrics**:
  - Validation `mAP50` reached `80.9%` peak (Epoch 33) and `80.0%` at Epoch 45.
  - Test `mAP50` across the 186 unseen test images reached `76.2%`.

---

## Environment Configuration

Create a `.env` file inside `UI_Design/` for local runs (never commit `.env` to Git):

```env
GEMINI_API_KEY=your-gemini-api-key
GOOGLE_CLIENT_ID=your-google-oauth-client-id
GOOGLE_CLIENT_SECRET=your-google-oauth-client-secret
FLASK_SECRET_KEY=your-random-session-secret
DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require
```

Notes:
- Add `http://localhost:5000/auth/google/callback` and `https://penpix-xxku.onrender.com/auth/google/callback` to **Authorized redirect URIs** in Google Cloud Console for Google Sign-In.
- If `DATABASE_URL` is omitted or unreachable, PenPix automatically initializes and uses local SQLite at `UI_Design/data/penpix_users.db`.

---

## Deployment on Render

PenPix is deployed on **Render** at **[https://penpix-xxku.onrender.com](https://penpix-xxku.onrender.com)** using:

- **Build Command:** `pip install -r requirements-render.txt`
- **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120 app:app`
- **Required Environment Variables on Render:**
  - `CLOUD_LITE=1`
  - `PYTHON_VERSION=3.11.11`
  - `FLASK_DEBUG=0`
  - `GEMINI_API_KEY`
  - `GOOGLE_CLIENT_ID`
  - `GOOGLE_CLIENT_SECRET`
  - `FLASK_SECRET_KEY`
  - `DATABASE_URL`

---

## How to Run Locally

From inside the `UI_Design/` directory (using the parent workspace `.venv`):

```powershell
..\.venv\Scripts\python.exe app.py
```

Or from the parent `HAI(DrawX)/` directory:

```powershell
.\.venv\Scripts\python.exe UI_Design\app.py
```

Then open `http://localhost:5000` in your browser.
