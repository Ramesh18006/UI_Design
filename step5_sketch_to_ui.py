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
import importlib.util
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
MODEL_WEIGHTS = os.path.join(BASE_DIR, "data", "prepared", "models", "drawx_detector", "weights", "best.pt")
EASYOCR_MODEL_DIR = os.path.join(BASE_DIR, "data", "prepared", "easyocr_models")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "data", "prepared", "generated_ui")

# Fastest reliable Flash Lite models first (0.4s-1.5s), full Flash models as fallback
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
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
    from google.genai import types
    # Fail fast (20s timeout) so slow/overloaded endpoints fall back immediately
    _GEMINI_CLIENT = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=20000),
    )
    return _GEMINI_CLIENT


def _ensure_pil_rgb(image_input, max_side=1400):
    """Converts a file path or PIL image into an EXIF-corrected RGB PIL Image."""
    if isinstance(image_input, str):
        with Image.open(image_input) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    else:
        rgb = ImageOps.exif_transpose(image_input).convert("RGB")

    if max_side and max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return rgb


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


def _extract_yolo_items(model, pil_img, conf):
    """Runs YOLO once on pil_img and returns raw component dicts."""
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
    return raw_items


def is_cloud_lite():
    """True when running in lightweight cloud mode (e.g. Render 512MB) or without ultralytics."""
    if os.getenv("CLOUD_LITE", "").strip() == "1":
        return True
    return importlib.util.find_spec("ultralytics") is None


def auto_orient_sketch(image_input, conf=0.20):
    """
    Checks if a sideways phone photo (without EXIF tag) needs rotation.
    Uses Gemini Vision orientation check in CLOUD_LITE mode, or YOLO locally.
    Returns (upright_pil_img, rotated_deg).
    """
    pil_img = _ensure_pil_rgb(image_input)

    if is_cloud_lite():
        client = get_gemini_client()
        if client is not None:
            try:
                resp = _generate_with_flash_fallback(
                    client,
                    contents=[
                        pil_img,
                        'Look at the handwritten text and top header/title of this UI sketch. '
                        'Which edge of THIS image is the TOP of the UI page currently sitting on: '
                        '"top", "right", "bottom", or "left"? '
                        'Return ONLY JSON: {"header_edge": "top"}',
                    ],
                    config={"response_mime_type": "application/json"},
                )
                edge = str(json.loads(_strip_code_fences(resp.text)).get("header_edge", "top")).strip().lower()
                deg = {"top": 0, "right": 90, "bottom": 180, "left": 270}.get(edge, 0)
                if deg in (90, 180, 270):
                    return pil_img.rotate(deg, expand=True), deg
            except Exception:
                pass
        return pil_img, 0

    model = get_yolo_model()
    base_items = _extract_yolo_items(model, pil_img, conf)

    # If upright already finds plenty of UI elements, keep it as-is
    if len(base_items) >= 4:
        return pil_img, 0

    best_img = pil_img
    best_deg = 0
    best_score = len(base_items) + sum(it["confidence"] for it in base_items)

    for deg in (90, 270):
        cand_img = pil_img.rotate(deg, expand=True)
        cand_items = _extract_yolo_items(model, cand_img, conf)
        cand_score = len(cand_items) + sum(it["confidence"] for it in cand_items)
        if len(cand_items) >= max(4, len(base_items) * 2) and cand_score > best_score:
            best_img = cand_img
            best_deg = deg
            best_score = cand_score

    return best_img, best_deg


def detect_ui_components(image_input, conf=0.20):
    """
    Stage 1 (YOLO Eye): Finds UI bounding boxes and sorts them top-to-bottom.
    In CLOUD_LITE mode (no PyTorch/YOLO), returns [] so Gemini Vision handles full detection.
    """
    pil_img = _ensure_pil_rgb(image_input)
    if is_cloud_lite():
        return pil_img, []

    model = get_yolo_model()
    raw_items = _extract_yolo_items(model, pil_img, conf)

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
            if any(code in err_str for code in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "429", "timed out", "Timeout")):
                continue
            raise
    raise last_exc


def _boxes_overlap(box_a, box_b, thresh=0.35):
    """True if two [x1,y1,x2,y2] boxes overlap noticeably."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = max(1, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
    return (inter / min_area) >= thresh


def read_handwriting_with_easyocr(image_input, detections, reason=""):
    """
    Offline Local OCR Engine (Zero API limits!):
      1. Crops each YOLO-detected bounding box and reads handwriting locally.
      2. If YOLO found few elements, also scans the whole sketch for text lines
         so offline mode still captures headings, sidebar links, and buttons.
    """
    pil_img = _ensure_pil_rgb(image_input)
    img_w, img_h = pil_img.size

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

    # Full-page text fallback if YOLO only caught a few boxes
    if len(updated) <= 4:
        try:
            full_hits = reader.readtext(np.array(pil_img), detail=1, paragraph=False)
            for pts, txt, conf_ocr in full_hits:
                txt = str(txt).strip()
                if not txt or len(txt) < 2 or float(conf_ocr) < 0.25:
                    continue
                xs = [int(p[0]) for p in pts]
                ys = [int(p[1]) for p in pts]
                box = [max(0, min(xs) - 4), max(0, min(ys) - 4), min(img_w, max(xs) + 4), min(img_h, max(ys) + 4)]
                # If an existing empty YOLO box covers this text, populate it; otherwise add new
                matched_existing = False
                for ex in updated:
                    if _boxes_overlap(ex["box"], box, thresh=0.4):
                        ex["text"] = (ex["text"] + " " + txt).strip() if ex["text"] else txt
                        matched_existing = True
                        break
                if not matched_existing:
                    guess_type = "heading" if (box[1] < img_h * 0.18 or len(txt.split()) <= 3) else "text"
                    updated.append({
                        "type": guess_type,
                        "confidence": round(float(conf_ocr), 3),
                        "box": box,
                        "text": txt,
                        "source": "EasyOCR",
                    })
        except Exception:
            pass

    updated.sort(key=lambda item: (item["box"][1] // 35, item["box"][0]))
    for idx, item in enumerate(updated, start=1):
        item["id"] = idx

    annotated_img = draw_numbered_boxes(pil_img, updated)
    prefix = f"{reason} → " if reason else ""
    msg = f"{prefix}Local EasyOCR found/read {len(updated)} components (offline, unlimited)."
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
        if importlib.util.find_spec("easyocr") is not None:
            return read_handwriting_with_easyocr(pil_img, detections)
        # In CLOUD_LITE environments without EasyOCR, fall through to Gemini Vision
        mode = "auto"

    client = get_gemini_client()
    if client is None:
        if mode == "auto" and importlib.util.find_spec("easyocr") is not None:
            return read_handwriting_with_easyocr(
                pil_img, detections, reason="Gemini API key not set"
            )
        return (
            draw_numbered_boxes(pil_img, detections),
            detections,
            "Offline fallback: GEMINI_API_KEY not found. Using detected boxes only.",
        )

    vision_contents = [pil_img]
    if detections:
        annotated_for_vision = draw_numbered_boxes(pil_img, detections)
        vision_contents.append(annotated_for_vision)

    boxes_summary = [
        {
            "id": d["id"],
            "yolo_type": d["type"],
            "box_xyxy": d["box"],
        }
        for d in detections
    ]

    if detections:
        prompt = f"""You are an expert UI wireframe reader for PenPix.
I am giving you TWO images of the hand-drawn UI sketch (size {img_w}x{img_h} pixels):
  1. The clean original sketch image.
  2. The sketch with numbered YOLO detection boxes (#1, #2, ...).

Here are YOLO's detected boxes:
{json.dumps(boxes_summary, indent=2)}

YOUR TASKS:
1. For EACH existing box ID above, read all handwritten text inside/near that box and refine `type` if needed (valid types: button, heading, text, image, input, card).
2. Find ALL major hand-drawn UI elements, buttons, headings, navbars, upload boxes, inputs, icons, or cards that YOLO missed across the whole sketch (up to 18 items).
   For each missed element, return `box_2d` in normalized 0-1000 coordinates as `[ymin, xmin, ymax, xmax]`.
   Ignore faint bleed-through from the back of the paper or ruled lines.

Return ONLY valid JSON in this exact format:
{{
  "refined_yolo": [
    {{"id": 1, "type": "card", "text": "Upload your Design"}}
  ],
  "missed_elements": [
    {{"type": "button", "text": "upload", "box_2d": [750, 620, 820, 780]}}
  ]
}}"""
    else:
        prompt = f"""You are an expert UI wireframe reader for PenPix.
Inspect this hand-drawn UI sketch (size {img_w}x{img_h} pixels) and extract EVERY UI element on the page (up to 20 items): headings, logos, navigation items, buttons, upload zones, inputs, cards, and images.
Ignore faint bleed-through from the back of the paper or blank ruled lines.
For each element, return:
- `type`: one of `button`, `heading`, `text`, `image`, `input`, `card`
- `text`: exact handwritten text inside/near the element
- `box_2d`: normalized 0-1000 coordinates `[ymin, xmin, ymax, xmax]`

Return ONLY valid JSON in this exact format:
{{
  "elements": [
    {{"type": "heading", "text": "PenPix", "box_2d": [80, 160, 150, 310]}},
    {{"type": "button", "text": "upload", "box_2d": [600, 650, 670, 780]}}
  ]
}}"""

    vision_contents.append(prompt)
    try:
        response = _generate_with_flash_fallback(
            client,
            contents=vision_contents,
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

    if isinstance(parsed, list):
        extra_items = parsed
        refined_list = []
    else:
        refined_list = parsed.get("refined_yolo", [])
        extra_items = parsed.get("missed_elements") or parsed.get("elements") or []

    # Merge OCR readings & refined types back into YOLO detections
    refined_map = {
        int(item["id"]): item
        for item in refined_list
        if isinstance(item, dict) and "id" in item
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

    # Append missed / Gemini-detected components
    for extra in extra_items:
        if isinstance(extra.get("box_2d"), list) and len(extra["box_2d"]) == 4:
            ymin, xmin, ymax, xmax = [float(v) for v in extra["box_2d"]]
            x1 = max(0, min(img_w - 1, int(xmin * img_w / 1000.0)))
            y1 = max(0, min(img_h - 1, int(ymin * img_h / 1000.0)))
            x2 = max(x1 + 10, min(img_w, int(xmax * img_w / 1000.0)))
            y2 = max(y1 + 10, min(img_h, int(ymax * img_h / 1000.0)))
        elif isinstance(extra.get("box_xyxy"), list) and len(extra["box_xyxy"]) == 4:
            box = extra["box_xyxy"]
            x1 = max(0, min(img_w - 1, int(box[0])))
            y1 = max(0, min(img_h - 1, int(box[1])))
            x2 = max(x1 + 10, min(img_w, int(box[2])))
            y2 = max(y1 + 10, min(img_h, int(box[3])))
        else:
            continue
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

    prompt = f"""You are a senior frontend engineer converting a human-verified wireframe into clean, SIMPLE, easy-to-understand HTML5 + Tailwind CSS.

Here is the confirmed list of UI components (type, text, and bounding box `[x1, y1, x2, y2]`):
{json.dumps(components, indent=2)}

RULES:
1. Build ONE complete, self-contained HTML5 file including `<script src="https://cdn.tailwindcss.com"></script>`.
2. KEEP THE CODE SIMPLE AND READABLE (roughly 70-150 lines total):
   - Add short HTML comments before each section (e.g. `<!-- Top Navbar -->`, `<!-- Sidebar -->`, `<!-- Main Upload Area -->`).
   - Use clean semantic tags (`<header>`, `<aside>`, `<main>`, `<section>`, `<button>`, `<input>`) with clear Tailwind classes.
   - Do NOT add `<script>` blocks unless genuinely needed, do NOT invent unrelated dummy file names, and avoid huge multi-line SVGs (use simple short inline SVGs or emoji/icons).
3. Strictly match the spatial layout and EVERY label from the sketch & confirmed components list (exact text, sidebar vs top bar vs main card vs buttons).
4. Make the visual design crisp, modern, balanced, and polished (good spacing, subtle shadows, clean typography, nice contrast).
5. Return ONLY raw HTML starting with `<!DOCTYPE html>` and ending with `</html>` (no markdown fences)."""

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
