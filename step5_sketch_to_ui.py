"""
===========================================================================
 STEP 5: HYBRID SKETCH-TO-UI ENGINE (YOLO + Gemini Flash Vision OCR -> HTML)
===========================================================================
 Combines our custom-trained YOLOv8 UI Detector with Google Gemini Flash
 Vision for reading messy student handwriting and generating responsive
 HTML + Tailwind CSS code.

 Pipeline Stages:
   1. detect_ui_components()       -> YOLO finds bounding boxes & types
   2. read_handwriting_and_refine()-> Gemini Vision reads handwriting inside
                                      each box and spots missed elements
   3. generate_html_from_components()-> Turns human-confirmed layout + text
                                      into clean HTML + Tailwind CSS

 CLI Usage:
   python step5_sketch_to_ui.py --image path/to/sketch.jpg --conf 0.15
===========================================================================
"""

import os
import re
import sys
import json
import html
import types
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
MODEL_WEIGHTS = os.path.join(BASE_DIR, "data", "prepared", "models", "drawx_detector", "weights", "best.pt")
EASYOCR_MODEL_DIR = os.path.join(BASE_DIR, "data", "prepared", "easyocr_models")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "data", "prepared", "generated_ui")

GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]

CLASS_COLORS = {
    "button":  (46, 204, 113),
    "heading": (52, 152, 219),
    "text":    (243, 156, 18),
    "image":   (231, 76, 60),
    "input":   (155, 89, 182),
    "card":    (26, 188, 156),
}

# Lazy-loaded singletons so Gradio doesn't reload weights on every click
_YOLO_MODEL = None
_GEMINI_CLIENT = None
_EASYOCR_READER = None


def get_easyocr_reader():
    """
    Loads and caches local EasyOCR reader for offline handwriting recognition.
    Provides a lightweight Pillow fallback for skimage.io.imread if scikit-image
    is unavailable on newer Python versions (e.g. Python 3.15).
    """
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        try:
            import skimage.io  # noqa: F401
        except ImportError:
            skimage_mod = types.ModuleType("skimage")
            io_mod = types.ModuleType("skimage.io")
            io_mod.imread = lambda path: np.array(Image.open(path).convert("RGB"))
            skimage_mod.io = io_mod
            sys.modules.setdefault("skimage", skimage_mod)
            sys.modules.setdefault("skimage.io", io_mod)

        import easyocr
        os.makedirs(EASYOCR_MODEL_DIR, exist_ok=True)
        _EASYOCR_READER = easyocr.Reader(
            ["en"],
            gpu=False,
            model_storage_directory=EASYOCR_MODEL_DIR,
            verbose=False,
        )
    return _EASYOCR_READER


def get_yolo_model():
    """Loads and caches our trained YOLOv8 model."""
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        if not os.path.exists(MODEL_WEIGHTS):
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_WEIGHTS}. Run step4_train_model.py first."
            )
        from ultralytics import YOLO
        _YOLO_MODEL = YOLO(MODEL_WEIGHTS)
    return _YOLO_MODEL


def get_gemini_client():
    """Loads GEMINI_API_KEY from UI_Design/.env and returns a Gemini Client (or None)."""
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT

    load_dotenv(ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    from google import genai
    _GEMINI_CLIENT = genai.Client(api_key=api_key)
    return _GEMINI_CLIENT


def _ensure_pil_rgb(image_input):
    """Converts a file path or PIL image into an RGB PIL Image."""
    if isinstance(image_input, str):
        with Image.open(image_input) as im:
            return im.convert("RGB")
    return image_input.convert("RGB")


def draw_numbered_boxes(pil_image, components):
    """
    Draws clean numbered bounding boxes (#1, #2, ...) on the sketch so the user
    can easily inspect and edit them in the Human-in-the-Loop table.
    """
    annotated = pil_image.copy()
    draw = ImageDraw.Draw(annotated)

    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for comp in components:
        x1, y1, x2, y2 = [int(v) for v in comp["box"]]
        comp_type = comp.get("type", "text").lower()
        comp_id = comp.get("id", 0)
        color = CLASS_COLORS.get(comp_type, (52, 73, 94))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        tag_text = f"#{comp_id} {comp_type.upper()}"
        bbox = draw.textbbox((0, 0), tag_text, font=font)
        tw = bbox[2] - bbox[0] + 8
        th = bbox[3] - bbox[1] + 6
        ty = max(0, y1 - th)
        draw.rectangle([x1, ty, x1 + tw, ty + th], fill=color)
        draw.text((x1 + 4, ty + 2), tag_text, fill=(255, 255, 255), font=font)

    return annotated


def detect_ui_components(image_input, conf=0.15):
    """
    Stage 1 (YOLO Eye): Finds UI bounding boxes and sorts them top-to-bottom,
    left-to-right.
    """
    pil_img = _ensure_pil_rgb(image_input)
    model = get_yolo_model()
    results = model.predict(source=pil_img, conf=float(conf), verbose=False)[0]

    raw_items = []
    for box in results.boxes:
        cid = int(box.cls[0])
        cname = model.names[cid]
        score = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        raw_items.append({
            "type": cname,
            "confidence": round(score, 3),
            "box": [x1, y1, x2, y2],
            "text": "",
            "source": "YOLO",
        })

    # Sort roughly by vertical band (every ~35px row), then left-to-right
    raw_items.sort(key=lambda item: (item["box"][1] // 35, item["box"][0]))

    for idx, item in enumerate(raw_items, start=1):
        item["id"] = idx

    annotated_img = draw_numbered_boxes(pil_img, raw_items)
    return annotated_img, raw_items


def _strip_code_fences(text):
    """Removes ```json ... ``` or ```html ... ``` wrappers from model responses."""
    cleaned = text.strip()
    match = re.match(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


def _generate_with_flash_fallback(client, contents, config=None):
    """Calls Gemini Flash and automatically tries fallback Flash models on 404/503/429."""
    last_exc = None
    for model_name in GEMINI_FALLBACK_MODELS:
        try:
            kwargs = {"model": model_name, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            if any(code in err_str for code in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429")):
                continue
            raise
    raise last_exc


def read_handwriting_with_easyocr(image_input, detections, reason=""):
    """
    Offline Local OCR Engine (Zero API limits!):
      Crops each YOLO-detected bounding box, upscales small text boxes for
      clarity, and reads handwriting locally using EasyOCR.
    """
    pil_img = _ensure_pil_rgb(image_input)
    img_w, img_h = pil_img.size

    if not detections:
        return draw_numbered_boxes(pil_img, detections), detections, "No boxes to read with EasyOCR."

    try:
        reader = get_easyocr_reader()
    except Exception as exc:
        prefix = f"{reason} " if reason else ""
        return (
            draw_numbered_boxes(pil_img, detections),
            detections,
            f"{prefix}EasyOCR unavailable ({exc}). You can still edit text manually!",
        )

    updated = []
    for det in detections:
        item = dict(det)
        x1, y1, x2, y2 = item["box"]
        pad = 6
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(img_w, x2 + pad)
        cy2 = min(img_h, y2 + pad)

        crop = pil_img.crop((cx1, cy1, cx2, cy2))
        cw, ch = crop.size
        # Upscale small crops so EasyOCR reads thin handwriting more accurately
        if cw > 0 and ch > 0 and min(cw, ch) < 120:
            scale = 2 if min(cw, ch) >= 50 else 3
            crop = crop.resize((cw * scale, ch * scale), Image.Resampling.BICUBIC)

        try:
            words = reader.readtext(np.array(crop), detail=0, paragraph=True)
            item["text"] = " ".join(w.strip() for w in words if str(w).strip()).strip()
        except Exception:
            item["text"] = ""

        item["source"] = "YOLO+EasyOCR"
        updated.append(item)

    annotated_img = draw_numbered_boxes(pil_img, updated)
    prefix = f"{reason} → " if reason else ""
    msg = f"{prefix}Local EasyOCR read handwriting across {len(updated)} YOLO boxes (offline, unlimited)."
    return annotated_img, updated, msg


def read_handwriting_and_refine(image_input, detections, ocr_mode="auto"):
    """
    Stage 2 (Dual OCR Engine: Gemini Flash Vision + Local EasyOCR):
      - ocr_mode='auto'    : Tries Gemini Flash Vision first; falls back to
                             local EasyOCR automatically if API limit/offline.
      - ocr_mode='gemini'  : Uses Gemini Flash Vision only.
      - ocr_mode='easyocr' : Uses local EasyOCR only (100% offline & unlimited).
      - ocr_mode='none'    : Keeps YOLO shapes only.
    Returns (updated_annotated_img, updated_components, status_message).
    """
    pil_img = _ensure_pil_rgb(image_input)
    img_w, img_h = pil_img.size
    mode = (ocr_mode or "auto").strip().lower()

    if mode == "none":
        return (
            draw_numbered_boxes(pil_img, detections),
            detections,
            f"YOLO detected {len(detections)} components (OCR skipped).",
        )

    if mode == "easyocr":
        return read_handwriting_with_easyocr(pil_img, detections)

    client = get_gemini_client()
    if client is None:
        if mode == "auto":
            return read_handwriting_with_easyocr(
                pil_img, detections, reason="Gemini API key not set"
            )
        return (
            draw_numbered_boxes(pil_img, detections),
            detections,
            "Offline fallback: GEMINI_API_KEY not found in .env. Using YOLO detections only.",
        )

    annotated_for_vision = draw_numbered_boxes(pil_img, detections)

    boxes_summary = [
        {
            "id": d["id"],
            "yolo_type": d["type"],
            "box_xyxy": d["box"],
        }
        for d in detections
    ]

    prompt = f"""You are an expert UI wireframe reader for a Human-AI Interaction tool called DrawX.
I am giving you TWO images of the exact same hand-drawn UI sketch (size {img_w}x{img_h} pixels):
  1. The clean original sketch image.
  2. The sketch with numbered YOLO detection boxes (#1, #2, ...).

Here are YOLO's detected boxes:
{json.dumps(boxes_summary, indent=2)}

YOUR TASKS:
1. For EACH existing YOLO box ID in the list, carefully read all handwritten text inside (or right on) that box.
   Also refine `type` ONLY if YOLO clearly mislabeled it (valid types: button, heading, text, image, input, card).
   For example, if a box says "Muscle Gain" or "5+ Experience" inside a rounded rectangle, its type is "card" (not "image"). If a box says "website name" or "log in", its type is "button" or "heading". If the handwriting explicitly describes an image (like "a person doing meditation image" or a drawn X/mountain icon), keep type as "image" and put that description in `text`.
2. Look across the WHOLE clean sketch for any major hand-drawn UI boxes, buttons, headings, navbars, inputs, or cards that YOLO completely missed. Add up to 15 missed elements with approximate `[x1, y1, x2, y2]` pixel coordinates (within width {img_w}, height {img_h}). Ignore faint background bleed-through from the back of the paper or unrelated margin notes.

Return ONLY valid JSON in this exact format:
{{
  "refined_yolo": [
    {{"id": 1, "type": "card", "text": "Plans."}}
  ],
  "missed_elements": [
    {{"type": "button", "text": "log in", "box_xyxy": [240, 105, 280, 125]}}
  ]
}}"""

    try:
        response = _generate_with_flash_fallback(
            client,
            contents=[pil_img, annotated_for_vision, prompt],
            config={"response_mime_type": "application/json"},
        )
        raw_json = _strip_code_fences(response.text)
        parsed = json.loads(raw_json)
    except Exception as exc:
        if mode == "auto":
            return read_handwriting_with_easyocr(
                pil_img,
                detections,
                reason=f"Gemini unavailable ({type(exc).__name__})",
            )
        return (
            draw_numbered_boxes(pil_img, detections),
            detections,
            f"Gemini OCR fallback (API error: {exc}). You can still edit labels manually!",
        )

    # Merge OCR readings & refined types back into YOLO detections
    refined_map = {
        int(item["id"]): item
        for item in parsed.get("refined_yolo", [])
        if "id" in item
    }

    merged = []
    for det in detections:
        item = dict(det)
        upd = refined_map.get(det["id"])
        if upd:
            new_type = str(upd.get("type", det["type"])).strip().lower()
            if new_type in CLASS_COLORS:
                item["type"] = new_type
            item["text"] = str(upd.get("text", "")).strip()
        merged.append(item)

    # Append missed components found by Gemini Vision
    for extra in parsed.get("missed_elements", []):
        box = extra.get("box_xyxy")
        if not isinstance(box, list) or len(box) != 4:
            continue
        x1 = max(0, min(img_w - 1, int(box[0])))
        y1 = max(0, min(img_h - 1, int(box[1])))
        x2 = max(x1 + 10, min(img_w, int(box[2])))
        y2 = max(y1 + 10, min(img_h, int(box[3])))
        etype = str(extra.get("type", "card")).strip().lower()
        if etype not in CLASS_COLORS:
            etype = "card"
        etext = str(extra.get("text", "")).strip()
        merged.append({
            "type": etype,
            "confidence": 0.90,
            "box": [x1, y1, x2, y2],
            "text": etext,
            "source": "Gemini+OCR",
        })

    # Re-sort cleanly top-to-bottom, left-to-right and reassign clean sequential IDs
    merged.sort(key=lambda item: (item["box"][1] // 35, item["box"][0]))
    for idx, item in enumerate(merged, start=1):
        item["id"] = idx

    updated_img = draw_numbered_boxes(pil_img, merged)
    msg = (
        f"Success! Detected {len(detections)} YOLO boxes + "
        f"{len(merged) - len(detections)} Gemini-recovered elements, with handwriting OCR applied."
    )
    return updated_img, merged, msg


def _build_deterministic_html(components):
    """
    Clean rule-based HTML + Tailwind CSS generator.
    Groups components into horizontal flex rows based on vertical Y coordinates,
    guaranteeing a valid fallback even without internet.
    """
    if not components:
        return "<!DOCTYPE html><html><body><p>No components confirmed.</p></body></html>"

    sorted_items = sorted(components, key=lambda c: (c["box"][1], c["box"][0]))

    # Group elements whose top Y coordinates are close into horizontal rows
    rows = []
    for item in sorted_items:
        y_top = item["box"][1]
        y_mid = (item["box"][1] + item["box"][3]) / 2.0
        placed = False
        for row in rows:
            row_mid = sum((r["box"][1] + r["box"][3]) / 2.0 for r in row) / len(row)
            if abs(y_mid - row_mid) < 42 or abs(y_top - row[0]["box"][1]) < 28:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    html_sections = []
    for row in rows:
        row.sort(key=lambda c: c["box"][0])
        row_parts = []
        for comp in row:
            ctype = comp.get("type", "text").lower()
            raw_text = comp.get("text", "").strip()
            safe_text = html.escape(raw_text) if raw_text else ctype.title()

            if ctype == "heading":
                row_parts.append(
                    f'<h2 class="text-2xl font-bold text-slate-900">{safe_text}</h2>'
                )
            elif ctype == "button":
                row_parts.append(
                    f'<button class="px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white font-medium rounded-lg shadow-sm transition">{safe_text}</button>'
                )
            elif ctype == "input":
                row_parts.append(
                    f'<input type="text" placeholder="{safe_text}" class="px-4 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500 bg-white min-w-[200px]" />'
                )
            elif ctype == "image":
                row_parts.append(
                    f'<div class="flex-1 min-w-[160px] h-40 bg-slate-100 border-2 border-dashed border-slate-300 rounded-xl flex items-center justify-center text-slate-500 text-sm p-4 text-center">{safe_text}</div>'
                )
            elif ctype == "card":
                row_parts.append(
                    f'<div class="flex-1 min-w-[160px] bg-white border border-slate-200 rounded-xl p-5 shadow-sm hover:shadow-md transition"><p class="font-semibold text-slate-800">{safe_text}</p></div>'
                )
            else:
                row_parts.append(
                    f'<p class="text-slate-600 text-base">{safe_text}</p>'
                )

        if len(row) == 1:
            html_sections.append(f'    <div class="w-full">{row_parts[0]}</div>')
        else:
            joined = "\n      ".join(row_parts)
            html_sections.append(
                f'    <div class="flex flex-wrap items-center justify-between gap-4">\n      {joined}\n    </div>'
            )

    body = "\n".join(html_sections)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DrawX Generated UI</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-900 min-h-screen p-6 md:p-10">
  <main class="max-w-5xl mx-auto space-y-6">
{body}
  </main>
</body>
</html>"""


def generate_html_from_components(components, original_image=None, use_gemini_polish=True):
    """
    Stage 3 (Human-Confirmed Layout -> Clean Tailwind HTML Code):
      Uses the exact list of components confirmed/edited by the human user.
      If use_gemini_polish is True and Gemini API is available, generates a rich
      modern responsive Tailwind CSS page faithful to the sketch + human edits.
    """
    if not components:
        return _build_deterministic_html([]), "No components provided."

    if not use_gemini_polish:
        return _build_deterministic_html(components), "Generated using local layout engine."

    client = get_gemini_client()
    if client is None:
        return _build_deterministic_html(components), "Generated locally (no Gemini API key)."

    prompt = f"""You are a senior frontend engineer converting a human-verified wireframe into clean, production-grade HTML + Tailwind CSS.

Here is the HUMAN-CONFIRMED list of UI components (with their exact type, text, and bounding box `[x1, y1, x2, y2]` on the page):
{json.dumps(components, indent=2)}

RULES:
1. Build ONE complete, self-contained HTML5 document including `<script src="https://cdn.tailwindcss.com"></script>`.
2. Strictly include EVERY component and EXACT text from the human-confirmed list above in the matching visual layout (top navbar, hero section, card grids, stats rows, CTAs, footer).
3. If an `image` component has descriptive text (like "a person doing meditation image"), render a clean stylized placeholder card with an SVG icon and that caption (or Unsplash-free inline visual) so nothing breaks offline.
4. Make the design crisp, modern, balanced, and responsive (clean spacing, modern typography, subtle shadows, clear primary CTA buttons).
5. Return ONLY raw HTML starting with `<!DOCTYPE html>` and ending with `</html>`. Do NOT wrap in markdown backticks."""

    contents = [prompt]
    if original_image is not None:
        contents.insert(0, _ensure_pil_rgb(original_image))

    try:
        response = _generate_with_flash_fallback(client, contents=contents)
        html_code = _strip_code_fences(response.text)
        if "<html" not in html_code.lower():
            raise ValueError("Model output did not contain an HTML document.")
        return html_code, "Generated clean responsive HTML + Tailwind CSS using human-confirmed components!"
    except Exception as exc:
        fallback = _build_deterministic_html(components)
        return fallback, f"Used local HTML fallback (Gemini error: {exc})."


def main():
    parser = argparse.ArgumentParser(description="DrawX Hybrid Sketch-to-UI CLI")
    parser.add_argument("--image", required=True, help="Path to hand-drawn UI sketch image")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLO confidence threshold")
    parser.add_argument(
        "--ocr",
        choices=["auto", "gemini", "easyocr", "none"],
        default="auto",
        help="OCR engine: auto (Gemini + EasyOCR fallback), gemini, easyocr, or none",
    )
    parser.add_argument("--out", default=None, help="Output HTML file path")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"ERROR: Image not found: {args.image}")
        return

    print("=" * 65)
    print(" STEP 5: DRAWX HYBRID SKETCH-TO-UI PIPELINE ")
    print("=" * 65)

    print("[1/3] Running YOLOv8 layout detector...")
    _, detections = detect_ui_components(args.image, conf=args.conf)
    print(f"      Found {len(detections)} initial boxes.")

    print(f"[2/3] Running Handwriting OCR (mode={args.ocr})...")
    annotated_img, components, ocr_msg = read_handwriting_and_refine(
        args.image, detections, ocr_mode=args.ocr
    )
    print(f"      {ocr_msg}")

    for c in components:
        print(f"      #{c['id']:>2} [{c['type'].upper():<7}] ({c['source']:<10}): {c['text']}")

    print("[3/3] Generating HTML + Tailwind CSS code...")
    html_code, gen_msg = generate_html_from_components(components, original_image=args.image)
    print(f"      {gen_msg}")

    os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_html = args.out or os.path.join(DEFAULT_OUTPUT_DIR, f"{stem}_ui.html")
    out_img = os.path.join(DEFAULT_OUTPUT_DIR, f"{stem}_detected.jpg")

    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_code)
    annotated_img.save(out_img)

    print("\n" + "=" * 65)
    print(f" Saved annotated sketch : {out_img}")
    print(f" Saved generated UI HTML: {out_html}")
    print("=" * 65)


if __name__ == "__main__":
    main()
