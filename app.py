"""
app.py — PenPix Flask Web Application
======================================
Converts hand-drawn UI sketches into clean HTML + Tailwind CSS code.

Routes:
  GET  /                      → Home page (upload sketch)
  POST /analyze               → Save upload, show loading animation
  POST /analyze/run           → Run YOLO + OCR + HTML generation (from loading page)
  GET  /results/<session_id>  → Show results (annotated image + code + HITL table)
  POST /regenerate/<session_id> → Re-run HTML generation with edited component table
  GET  /export/<session_id>   → Download ZIP (sketch + HTML + README)
  GET  /session-image/<id>/annotated → Serve annotated sketch image
  GET  /session-html/<session_id>    → Serve raw HTML file
  GET  /project-image/<id>/preview   → Serve saved project preview thumbnail
  GET  /login/google          → Start Google OAuth flow
  GET  /auth/google/callback  → Google OAuth callback
  GET  /logout                → Clear session
"""

import os
import sys
import uuid
import json
import base64
import shutil
import zipfile
import tempfile
import subprocess
import traceback
from io import BytesIO
from functools import wraps
from datetime import datetime
from pathlib import Path

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, send_file, jsonify
)
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv

# ── Path setup ──────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent          # UI_Design/
STATIC_DIR  = BASE_DIR / "static"
SESSION_DIR = BASE_DIR / "data" / "sessions" # each session gets a folder
UPLOAD_DIR  = BASE_DIR / "data" / "uploads"  # original uploads

# Make sure session and upload folders exist
SESSION_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Add UI_Design to path so we can import step5_sketch_to_ui
sys.path.insert(0, str(BASE_DIR))

# Load .env (Gemini API key, Google OAuth credentials)
load_dotenv(BASE_DIR / ".env")

# ── Import our AI pipeline ───────────────────────────────────────────────────
# We import lazily inside functions to avoid crashing if packages not ready
def load_pipeline():
    """Import the sketch-to-UI pipeline functions. Returns the module."""
    import step5_sketch_to_ui as pipeline
    return pipeline

# ── Database helper ──────────────────────────────────────────────────────────
import db as penpix_db
penpix_db.init_db()   # Create tables if they don't exist

# ── Flask app setup ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Secret key for session cookies — change this to something random in production!
app.secret_key = os.getenv("FLASK_SECRET_KEY", "penpix-secret-change-me-2026")

# Max upload size: 20 MB
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

# Allowed image extensions
ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# ── Google OAuth setup ───────────────────────────────────────────────────────
google_oauth_client = None
if os.getenv("GOOGLE_CLIENT_ID") and os.getenv("GOOGLE_CLIENT_SECRET"):
    try:
        from authlib.integrations.flask_client import OAuth
        oauth = OAuth(app)
        google_oauth_client = oauth.register(
            name="google",
            client_id=os.getenv("GOOGLE_CLIENT_ID"),
            client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
            server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
            client_kwargs={"scope": "openid email profile"},
        )
    except Exception as _oauth_err:
        print(f"[WARN] Could not initialize Google OAuth: {_oauth_err}")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed image extension."""
    return Path(filename).suffix.lower() in ALLOWED


def get_session_dir(session_id: str) -> Path:
    """Return the folder for a specific analysis session."""
    folder = SESSION_DIR / session_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def get_user_projects():
    """Get project history for the currently logged-in user."""
    user_id = session.get("user_id")
    if not user_id:
        return []
    return penpix_db.get_user_projects(user_id)


def render_ui_screenshot(html_path: str, out_png_path: str) -> bool:
    """
    Render generated_ui.html into a crisp 1280x820 PNG image (ui_design.png)
    using headless Chrome, Edge, or Linux Chromium so it works locally & in cloud.
    """
    browser_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("google-chrome"),
    ]
    browser = next((p for p in browser_candidates if p and os.path.exists(p)), None)
    if not browser:
        return False

    file_url = Path(html_path).resolve().as_uri()
    abs_out = os.path.abspath(out_png_path)
    try:
        with tempfile.TemporaryDirectory() as tmp_profile:
            res = subprocess.run(
                [
                    browser,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    f"--user-data-dir={tmp_profile}",
                    "--window-size=1280,820",
                    "--hide-scrollbars",
                    "--virtual-time-budget=2500",
                    f"--screenshot={abs_out}",
                    file_url,
                ] if os.name != "nt" else [
                    browser,
                    "--headless=new",
                    "--disable-gpu",
                    f"--user-data-dir={tmp_profile}",
                    "--window-size=1280,820",
                    "--hide-scrollbars",
                    "--virtual-time-budget=2500",
                    f"--screenshot={abs_out}",
                    file_url,
                ],
                capture_output=True,
                timeout=18,
            )
            return res.returncode == 0 and os.path.exists(abs_out) and os.path.getsize(abs_out) > 1024
    except Exception as exc:
        print(f"[WARN] UI screenshot render skipped: {exc}")
        return False


def _encode_file_b64(path: str) -> str:
    """Read a binary file and return base64 string, or '' if missing."""
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _restore_session_from_db(session_id: str, proj: dict = None) -> bool:
    """
    If local session files were wiped (e.g. after cloud redeploy/restart),
    reconstruct them cleanly from Neon Postgres project data.
    """
    sess_dir = get_session_dir(session_id)
    meta_file = sess_dir / "meta.json"
    if meta_file.exists():
        return True

    if proj is None:
        proj = penpix_db.get_project_by_session(session_id, user_id=session.get("user_id"))
    if not proj:
        return False

    html_code = proj.get("html_code") or ""
    det_raw   = proj.get("detections_json") or "[]"
    ui_b64    = proj.get("ui_design_b64") or ""

    if html_code:
        with open(sess_dir / "generated_ui.html", "w", encoding="utf-8") as f:
            f.write(html_code)
        with open(sess_dir / "html_code.txt", "w", encoding="utf-8") as f:
            f.write(html_code)

    with open(sess_dir / "detections.json", "w", encoding="utf-8") as f:
        f.write(det_raw)

    if ui_b64:
        with open(sess_dir / "ui_design.png", "wb") as f:
            f.write(base64.b64decode(ui_b64))

    meta = {
        "session_id": session_id,
        "original_name": proj.get("name", "PenPix Sketch").replace("Sketch — ", ""),
        "created_at": str(proj.get("created_at", "")),
        "ocr_mode": "auto",
        "status": "done",
    }
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return True


def login_required(view_fn):
    """Require a registered, logged-in user before accessing PenPix workspace routes."""
    @wraps(view_fn)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please sign in or create an account to use PenPix.")
            return redirect(url_for("login"))
        return view_fn(*args, **kwargs)
    return wrapper


def _set_user_session(user: dict):
    """Store logged-in user details cleanly in Flask session."""
    session["user_id"]     = user["id"]
    session["user_email"]  = user.get("email", "")
    session["user_name"]   = user.get("name", "User")
    session["user_avatar"] = user.get("avatar_url", "")


# ============================================================
# AUTHENTICATION (Email/Password + Google OAuth)
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    """Sign in an existing registered user with email + password."""
    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = penpix_db.get_user_by_email(email)
        if not user or not user.get("password_hash") or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password. If you registered with Google, click 'Continue with Google'.")
            return render_template("auth.html", mode="login")

        _set_user_session(user)
        return redirect(url_for("home"))

    return render_template("auth.html", mode="login")


@app.route("/register", methods=["GET", "POST"])
def register():
    """Register a new PenPix user account."""
    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or len(password) < 6:
            flash("Please provide your name, a valid email, and a password (min 6 characters).")
            return render_template("auth.html", mode="register")

        if penpix_db.get_user_by_email(email):
            flash("An account with that email already exists. Please sign in.")
            return render_template("auth.html", mode="login")

        try:
            pw_hash = generate_password_hash(password)
            user = penpix_db.create_email_user(name, email, pw_hash)
            _set_user_session(user)
            return redirect(url_for("home"))
        except Exception as exc:
            flash(f"Registration failed: {str(exc)[:180]}")
            return render_template("auth.html", mode="register")

    return render_template("auth.html", mode="register")


# ============================================================
# HOME PAGE (Registered Users Only)
# ============================================================

@app.route("/")
@login_required
def home():
    """Show the main upload page with the user's past records."""
    projects = get_user_projects()
    return render_template("home.html", projects=projects)


# ============================================================
# STEP 1: Handle upload → show loading animation
# ============================================================

@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    """
    Receive the uploaded sketch.
    Save it to disk, then show the loading animation page.
    The loading page will auto-POST to /analyze/run to kick off processing.
    """
    # Validate file was uploaded
    if "sketch" not in request.files:
        flash("No file uploaded. Please choose a sketch image.")
        return redirect(url_for("home"))

    file = request.files["sketch"]
    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("home"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a JPG, PNG, or WEBP image.")
        return redirect(url_for("home"))

    # Create a unique session ID for this analysis run
    sid = str(uuid.uuid4())[:8]   # short 8-char ID, e.g. "a3f7c2d1"
    sess_dir = get_session_dir(sid)

    # Save the uploaded sketch
    ext = Path(file.filename).suffix.lower()
    sketch_path = sess_dir / f"sketch{ext}"
    file.save(str(sketch_path))

    # Store options and paths in a JSON metadata file
    meta = {
        "session_id":   sid,
        "sketch_path":  str(sketch_path),
        "ocr_mode":     request.form.get("ocr_mode", "auto"),
        "confidence":   float(request.form.get("confidence", 0.20)),
        "original_name": file.filename,
        "created_at":   datetime.now().isoformat(),
        "status":       "uploaded"   # will become "done" or "error"
    }
    with open(sess_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Show loading animation — it will auto-submit to /analyze/run
    return render_template("loading.html", session_id=sid)


# ============================================================
# STEP 2: Run the AI pipeline (from loading page form submission)
# ============================================================

@app.route("/analyze/run", methods=["POST"])
@login_required
def analyze_run():
    """
    Actually run the YOLO + OCR + HTML generation pipeline.
    Called automatically by the loading page's hidden form.
    On success → redirect to /results/<session_id>
    On error   → redirect home with error message
    """
    sid = request.form.get("session_id", "")
    sess_dir = get_session_dir(sid)
    meta_file = sess_dir / "meta.json"

    # Load the metadata saved in /analyze
    if not meta_file.exists():
        flash("Session expired or not found. Please upload again.")
        return redirect(url_for("home"))

    with open(meta_file) as f:
        meta = json.load(f)

    sketch_path = meta["sketch_path"]
    ocr_mode    = meta["ocr_mode"]
    confidence  = meta["confidence"]

    try:
        # ── Run the AI pipeline ────────────────────────────────────
        pipeline = load_pipeline()

        # Stage 0: Fix EXIF / sideways phone orientation automatically
        upright_pil, rotated_deg = pipeline.auto_orient_sketch(sketch_path, conf=confidence)
        if rotated_deg != 0:
            upright_pil.save(sketch_path)

        # Stage 1: YOLO detection (returns annotated_img, raw_items)
        _, detections_raw = pipeline.detect_ui_components(upright_pil, conf=confidence)

        # Stage 2: OCR — read handwriting & recover missed elements
        annotated_pil, detections_with_text, ocr_msg = pipeline.read_handwriting_and_refine(
            upright_pil, detections_raw, ocr_mode=ocr_mode
        )

        # Save Stage 2 annotated image
        annotated_dest = str(sess_dir / "annotated.jpg")
        annotated_pil.save(annotated_dest, quality=92)

        # Stage 3: Generate simple, readable HTML code (returns html_code, gen_msg)
        html_code, gen_msg = pipeline.generate_html_from_components(
            detections_with_text, original_image=upright_pil
        )

        # Save HTML files
        html_dest = str(sess_dir / "generated_ui.html")
        with open(html_dest, "w", encoding="utf-8") as f:
            f.write(html_code)

        # Stage 4: Render generated HTML into a crisp UI design image (ui_design.png)
        ui_design_dest = str(sess_dir / "ui_design.png")
        has_ui_design = render_ui_screenshot(html_dest, ui_design_dest)

        # Save detections JSON for HITL editing
        with open(sess_dir / "detections.json", "w", encoding="utf-8") as f:
            json.dump(detections_with_text, f, indent=2)

        # Save the HTML code string for display (same content, .txt for easy reading)
        with open(sess_dir / "html_code.txt", "w", encoding="utf-8") as f:
            f.write(html_code)

        result = {
            "detections": detections_with_text,
            "annotated_image_path": annotated_dest,
            "html_code": html_code,
        }

        # Update metadata
        meta["status"]          = "done"
        meta["annotated_path"]  = annotated_dest
        meta["html_path"]       = html_dest
        meta["ui_design_path"]  = ui_design_dest if has_ui_design else ""
        meta["ocr_msg"]         = ocr_msg
        meta["component_count"] = len(result["detections"])

        with open(meta_file, "w") as f:
            json.dump(meta, f, indent=2)

        # Save past record to Neon PostgreSQL (or local SQLite fallback)
        user_id = session.get("user_id")
        if user_id:
            project_name = f"Sketch — {meta['original_name']}"
            ui_design_b64 = _encode_file_b64(ui_design_dest) if has_ui_design else ""
            penpix_db.save_project(
                user_id         = user_id,
                session_id      = sid,
                name            = project_name,
                sketch_path     = sketch_path,
                html_path       = html_dest,
                preview_path    = ui_design_dest if has_ui_design else annotated_dest,
                html_code       = html_code,
                detections_json = json.dumps(detections_with_text),
                ui_design_b64   = ui_design_b64,
            )

        # ── Success → go to results ────────────────────────────────
        return redirect(url_for("results", session_id=sid))

    except Exception as e:
        # Something went wrong — log the error and show it to the user
        error_msg = traceback.format_exc()
        print(f"[ERROR] analyze_run failed for session {sid}:\n{error_msg}")

        meta["status"] = "error"
        meta["error"]  = str(e)
        with open(meta_file, "w") as f:
            json.dump(meta, f, indent=2)

        flash(f"Analysis failed: {str(e)[:200]}")
        return redirect(url_for("home"))


# ============================================================
# RESULTS PAGE
# ============================================================

@app.route("/results/<session_id>")
@login_required
def results(session_id):
    """Show the generated UI design image, HITL table, and HTML code."""
    current_project_id = None
    sess_dir  = SESSION_DIR / session_id
    meta_file = sess_dir / "meta.json"

    # If the user clicked a saved project from the sidebar, session_id may be a DB integer ID
    if not meta_file.exists() and session_id.isdigit():
        proj = penpix_db.get_project(int(session_id))
        if proj and proj.get("user_id") == session.get("user_id"):
            current_project_id = proj["id"]
            real_sid = proj.get("session_id") or (Path(proj["html_path"]).parent.name if proj.get("html_path") else "")
            if real_sid:
                session_id = real_sid
                _restore_session_from_db(session_id, proj=proj)
                sess_dir = SESSION_DIR / session_id
                meta_file = sess_dir / "meta.json"
    elif not meta_file.exists():
        _restore_session_from_db(session_id)

    if not meta_file.exists():
        flash("Results not found. Session may have expired.")
        return redirect(url_for("home"))

    with open(meta_file) as f:
        meta = json.load(f)

    if meta.get("status") == "error":
        flash(f"Previous analysis failed: {meta.get('error', 'Unknown error')}")
        return redirect(url_for("home"))

    # Load detections for the HITL table
    det_file = sess_dir / "detections.json"
    detections = []
    if det_file.exists():
        with open(det_file) as f:
            detections = json.load(f)

    # Load HTML code for display
    html_code = ""
    code_file = sess_dir / "html_code.txt"
    if code_file.exists():
        with open(code_file, encoding="utf-8") as f:
            html_code = f.read()

    # Build a friendly project name from the original filename
    original = meta.get("original_name", "sketch")
    project_name = Path(original).stem.replace("_", " ").replace("-", " ").title()
    has_ui_design = (sess_dir / "ui_design.png").exists()

    return render_template(
        "results.html",
        session_id         = session_id,
        project_name       = project_name,
        detections         = detections,
        html_code          = html_code,
        has_ui_design      = has_ui_design,
        ocr_msg            = meta.get("ocr_msg", ""),
        current_project_id = current_project_id,
        projects           = get_user_projects()
    )


@app.route("/preview/<session_id>")
@login_required
def preview_html(session_id):
    """Render the generated HTML page live in the browser."""
    _restore_session_from_db(session_id)
    html_path = get_session_dir(session_id) / "generated_ui.html"
    if not html_path.exists():
        return "Generated UI not found", 404
    return send_file(str(html_path), mimetype="text/html")


@app.route("/session-image/<session_id>/ui_design")
@login_required
def session_ui_design(session_id):
    """Serve the rendered PNG image of the generated UI design."""
    _restore_session_from_db(session_id)
    img_path = get_session_dir(session_id) / "ui_design.png"
    if not img_path.exists():
        return "UI design image not found", 404
    return send_file(str(img_path), mimetype="image/png")


# ============================================================
# SERVE SESSION IMAGES
# ============================================================

@app.route("/session-image/<session_id>/annotated")
@login_required
def session_image(session_id):
    """Serve the annotated sketch image for a session."""
    img_path = get_session_dir(session_id) / "annotated.jpg"
    if not img_path.exists():
        img_path = get_session_dir(session_id) / "annotated.png"
    if not img_path.exists():
        return "Image not found", 404
    return send_file(str(img_path), mimetype="image/jpeg")


@app.route("/session-html/<session_id>")
@login_required
def session_html(session_id):
    """Serve the generated HTML file for direct download."""
    _restore_session_from_db(session_id)
    html_path = get_session_dir(session_id) / "generated_ui.html"
    if not html_path.exists():
        return "HTML file not found", 404
    return send_file(str(html_path),
                     mimetype="text/html",
                     as_attachment=True,
                     download_name="index.html")


@app.route("/project-image/<int:project_id>/preview")
@login_required
def project_image(project_id):
    """Serve a saved project's preview thumbnail (disk or Neon DB base64)."""
    proj = penpix_db.get_project(project_id)
    if not proj or proj.get("user_id") != session.get("user_id"):
        return "Image not found", 404
    if proj.get("preview_path") and os.path.exists(proj["preview_path"]):
        mime = "image/png" if proj["preview_path"].lower().endswith(".png") else "image/jpeg"
        return send_file(proj["preview_path"], mimetype=mime)
    if proj.get("ui_design_b64"):
        raw = base64.b64decode(proj["ui_design_b64"])
        return send_file(BytesIO(raw), mimetype="image/png")
    return "Image not found", 404


# ============================================================
# REGENERATE CODE (after HITL table edit)
# ============================================================

@app.route("/regenerate/<session_id>", methods=["POST"])
@login_required
def regenerate(session_id):
    """
    Re-run the HTML code generation using the user-edited component list.
    The user can change component types and labels in the HITL table,
    then click 'Regenerate Code' to get updated HTML.
    """
    sess_dir = get_session_dir(session_id)
    meta_file = sess_dir / "meta.json"

    if not meta_file.exists():
        flash("Session not found.")
        return redirect(url_for("home"))

    # Load user's edited component JSON
    components_json = request.form.get("components_json", "[]")
    try:
        components = json.loads(components_json)
    except json.JSONDecodeError:
        flash("Could not parse edited components. Please try again.")
        return redirect(url_for("results", session_id=session_id))

    try:
        pipeline = load_pipeline()

        with open(meta_file) as f:
            meta = json.load(f)

        # Merge user edits onto existing detections so bounding boxes & confidence are preserved
        det_file = sess_dir / "detections.json"
        existing = []
        if det_file.exists():
            with open(det_file, encoding="utf-8") as f:
                existing = json.load(f)

        merged_components = []
        for idx, edited in enumerate(components):
            base = dict(existing[idx]) if idx < len(existing) else {
                "id": idx + 1,
                "confidence": 1.0,
                "box": [0, idx * 60, 300, (idx + 1) * 60],
                "source": "Human",
            }
            edited_type = str(edited.get("type", "")).strip().lower()
            if edited_type:
                base["type"] = edited_type
            base["text"] = str(edited.get("text", "")).strip()
            base["notes"] = str(edited.get("notes", "")).strip()
            merged_components.append(base)

        # Re-generate HTML from the edited component list (returns html_code, gen_msg)
        html_code, _ = pipeline.generate_html_from_components(
            merged_components, original_image=meta.get("sketch_path")
        )

        # Save updated HTML and re-render UI design image
        html_dest = str(sess_dir / "generated_ui.html")
        with open(html_dest, "w", encoding="utf-8") as f:
            f.write(html_code)
        with open(sess_dir / "html_code.txt", "w", encoding="utf-8") as f:
            f.write(html_code)

        ui_design_dest = str(sess_dir / "ui_design.png")
        has_ui_design = render_ui_screenshot(html_dest, ui_design_dest)

        # Save updated detections
        det_json_str = json.dumps(merged_components, indent=2)
        with open(sess_dir / "detections.json", "w", encoding="utf-8") as f:
            f.write(det_json_str)

        penpix_db.update_project_by_session(
            session_id      = session_id,
            html_code       = html_code,
            detections_json = det_json_str,
            ui_design_b64   = _encode_file_b64(ui_design_dest) if has_ui_design else "",
        )

        return redirect(url_for("results", session_id=session_id))

    except Exception as e:
        flash(f"Regeneration failed: {str(e)[:200]}")
        return redirect(url_for("results", session_id=session_id))


# ============================================================
# EXPORT ZIP
# ============================================================

@app.route("/export/<session_id>")
@login_required
def export_zip(session_id):
    """
    Create and download a ZIP file containing:
      - ui_design.png  (the rendered result UI design image)
      - index.html     (the generated Tailwind HTML)
      - README.txt     (summary of detected components)
    """
    _restore_session_from_db(session_id)
    sess_dir  = get_session_dir(session_id)
    meta_file = sess_dir / "meta.json"

    if not meta_file.exists():
        flash("Session not found for export.")
        return redirect(url_for("home"))

    with open(meta_file) as f:
        meta = json.load(f)

    ui_design_path = sess_dir / "ui_design.png"
    html_path      = sess_dir / "generated_ui.html"
    det_file       = sess_dir / "detections.json"

    # Load detections for the README
    detections = []
    if det_file.exists():
        with open(det_file) as f:
            detections = json.load(f)

    # Build README text
    readme_lines = [
        "PenPix — Sketch to Solid UI",
        "=" * 36,
        "",
        f"Original sketch: {meta.get('original_name', 'unknown')}",
        f"Generated at:    {meta.get('created_at', 'unknown')}",
        f"OCR mode:        {meta.get('ocr_mode', 'auto')}",
        "",
        "Generated UI Components:",
        "-" * 24,
    ]
    for i, det in enumerate(detections, 1):
        label = det.get("text") or "(no text)"
        ctype = det.get("type") or det.get("class_name") or "?"
        readme_lines.append(f"  {i:2}. [{ctype.upper():8}] {label}")

    readme_lines += [
        "",
        "Files in this ZIP:",
        "  - ui_design.png  → Image of your generated UI design",
        "  - index.html     → Clean HTML + Tailwind code (open in any browser)",
        "  - README.txt     → This file",
        "",
        "Built with PenPix · Sketch to Solid UI",
    ]
    readme_text = "\n".join(readme_lines)

    # Create the ZIP file
    zip_path = sess_dir / "penpix_export.zip"
    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
        if ui_design_path.exists():
            zf.write(str(ui_design_path), "ui_design.png")

        if html_path.exists():
            zf.write(str(html_path), "index.html")

        zf.writestr("README.txt", readme_text)

    return send_file(
        str(zip_path),
        mimetype="application/zip",
        as_attachment=True,
        download_name="penpix_export.zip"
    )


# ============================================================
# GOOGLE OAUTH (Login / Callback / Logout)
# ============================================================

@app.route("/login/google")
def login_google():
    """
    Start the Google OAuth login flow.
    Requires GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env
    """
    if google_oauth_client is None:
        flash(
            "Google login is not configured yet. "
            "Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET to your .env file."
        )
        return redirect(url_for("home"))

    # Keep session cookies on 'localhost' so the callback state matches Google's redirect URI
    if request.host.startswith("127.0.0.1"):
        return redirect("http://localhost:5000/login/google")

    try:
        public_base = os.getenv("PUBLIC_URL", "").strip().rstrip("/")
        render_url  = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
        space_host  = os.getenv("SPACE_HOST", "").strip()
        if public_base:
            redirect_uri = f"{public_base}/auth/google/callback"
        elif render_url:
            redirect_uri = f"{render_url}/auth/google/callback"
        elif space_host:
            redirect_uri = f"https://{space_host}/auth/google/callback"
        elif request.host.startswith(("localhost", "127.0.0.1")):
            redirect_uri = "http://localhost:5000/auth/google/callback"
        else:
            redirect_uri = url_for("auth_callback", _external=True, _scheme="https")
        return google_oauth_client.authorize_redirect(redirect_uri)
    except Exception as e:
        flash(f"Login error: {str(e)}")
        return redirect(url_for("home"))


@app.route("/auth/google/callback")
def auth_callback():
    """
    Google redirects here after the user approves login.
    We read their profile and store it in the Flask session.
    """
    if google_oauth_client is None:
        flash("Google OAuth not configured.")
        return redirect(url_for("home"))

    try:
        # Exchange authorization code for token
        token     = google_oauth_client.authorize_access_token()
        user_info = token.get("userinfo")
        if not user_info:
            user_info = google_oauth_client.userinfo()

        google_sub = user_info.get("sub", "")
        email      = user_info.get("email", "")
        name       = user_info.get("name", "User")
        avatar_url = user_info.get("picture", "")

        # Save to DB (creates user if first login)
        user = penpix_db.get_or_create_google_user(google_sub, email, name, avatar_url)
        _set_user_session(user)

        return redirect(url_for("home"))

    except Exception as e:
        print(f"[ERROR] Google OAuth callback failed:\n{traceback.format_exc()}")
        flash(f"Login failed: {str(e)}")
        return redirect(url_for("login"))


@app.route("/logout")
def logout():
    """Clear the user's session and redirect to login."""
    session.clear()
    return redirect(url_for("login"))


def _warmup_yolo():
    """Preload and warm up YOLOv8 weights once at startup (skipped in CLOUD_LITE mode)."""
    if os.getenv("CLOUD_LITE", "").strip() == "1":
        print("[INIT] Running in CLOUD_LITE mode (Gemini Vision sketch engine).")
        return
    try:
        print("[INIT] Preloading PenPix YOLO detector...")
        from PIL import Image as _PILImage
        model = load_pipeline().get_yolo_model()
        model.predict(source=_PILImage.new("RGB", (64, 64), (255, 255, 255)), verbose=False)
        print("[INIT] YOLO model warmed up and ready!")
    except Exception as _preload_err:
        print(f"[WARN] YOLO preload skipped: {_preload_err}")


if os.getenv("PRELOAD_YOLO") == "1":
    _warmup_yolo()


# ============================================================
# RUN THE SERVER
# ============================================================

if __name__ == "__main__":
    _warmup_yolo()
    port = int(os.getenv("PORT", 5000))
    print("=" * 50)
    print("  PenPix — Sketch to Solid UI")
    print(f"  Open your browser at: http://localhost:{port}")
    print("=" * 50)
    app.run(
        host="0.0.0.0",
        port=port,
        debug=os.getenv("FLASK_DEBUG", "1") == "1",
        use_reloader=False
    )
