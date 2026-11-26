"""
===========================================================================
 STEP 3: PREPARE MERGED & PAPER-REALISTIC YOLO DATASET (DrawX Project)
===========================================================================
 Builds a clean, balanced, leak-free YOLOv8 dataset combining:
   1. Stanford Sketch2Code (cleaned in Step 2, split 70/15/15 by page_id)
   2. Roboflow WireframesMerged (deduplicated, split cleanly into train/val/test)
   3. Full-Page Wireframe Composer (combines real hand-drawn Button, Card,
      Image crops from WireframesMerged with hand-drawn Input, Heading, Text)
   4. Realistic Ruled-Paper & Phone Camera Augmentation (blue/black pen ink,
      notebook horizontal lines, uneven lighting & subtle shadow)

 6 Clean UI Classes:
   0: button   1: heading   2: text   3: image   4: input   5: card
===========================================================================
"""

import os
import re
import glob
import json
import shutil
import random
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_STANFORD_DIR = os.path.join(BASE_DIR, "data", "raw", "sketch2code_dataset_v1_cleaned")
RAW_ROBOFLOW_DIR = os.path.join(BASE_DIR, "data", "raw", "WireframesMerged.v3-version1.yolov8")
ANNOTATIONS_FILE = os.path.join(BASE_DIR, "data", "annotations", "annotations.json")
YOLO_DIR = os.path.join(BASE_DIR, "data", "prepared", "yolo")
SAMPLES_DIR = os.path.join(BASE_DIR, "data", "prepared", "yolo_samples")

CLASSES = ["button", "heading", "text", "image", "input", "card"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

CLASS_COLORS = {
    "button":  (46, 204, 113),
    "heading": (52, 152, 219),
    "text":    (243, 156, 18),
    "image":   (231, 76, 60),
    "input":   (155, 89, 182),
    "card":    (26, 188, 156),
}

# WireframesMerged class mapping:
# 0: Alert (skipped), 1: Button -> button, 2: Card -> card, 3: Data Table (skipped), 4: Image -> image
ROBOFLOW_CLASS_MAP = {
    1: "button",
    2: "card",
    4: "image",
}

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Number of realistic paper-rendered Stanford train copies & composed full pages
STANFORD_PAPER_COPIES_TRAIN = 200
COMPOSED_COUNTS = {
    "train": 420,
    "val":   80,
    "test":  80,
}

# Handwriting-like Windows fonts (falls back safely if missing)
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoesc.ttf",   # Segoe Script (handwriting)
    r"C:\Windows\Fonts\segoepr.ttf",   # Segoe Print (handwriting)
    r"C:\Windows\Fonts\comic.ttf",     # Comic Sans
    r"C:\Windows\Fonts\arial.ttf",
]


def load_handwriting_fonts():
    """Loads available handwriting-style fonts at multiple sizes."""
    fonts = []
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            for size in [15, 18, 22, 26]:
                try:
                    fonts.append(ImageFont.truetype(path, size))
                except Exception:
                    pass
            if fonts:
                break
    return fonts


def convert_box_to_yolo(box, img_w, img_h):
    """Converts [x, y, w, h] pixel box into clamped normalized YOLO format."""
    bx, by, bw, bh = box

    x_center = (bx + bw / 2.0) / img_w
    y_center = (by + bh / 2.0) / img_h
    norm_w   = bw / img_w
    norm_h   = bh / img_h

    x_center = max(0.001, min(0.999, x_center))
    y_center = max(0.001, min(0.999, y_center))
    norm_w   = max(0.005, min(0.990, norm_w))
    norm_h   = max(0.005, min(0.950, norm_h))

    return x_center, y_center, norm_w, norm_h


def reset_yolo_directory():
    """Clears old YOLO files and label caches so stale labels never remain."""
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            folder = os.path.join(YOLO_DIR, sub, split)
            os.makedirs(folder, exist_ok=True)
            for fpath in glob.glob(os.path.join(folder, "*")):
                if os.path.isfile(fpath):
                    os.remove(fpath)
    for cache_file in glob.glob(os.path.join(YOLO_DIR, "**", "*.cache"), recursive=True):
        if os.path.isfile(cache_file):
            os.remove(cache_file)
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    for old_sample in glob.glob(os.path.join(SAMPLES_DIR, "*")):
        if os.path.isfile(old_sample):
            os.remove(old_sample)


def write_yolo_label_file(txt_path, boxes_with_cats, img_w, img_h, split_counter):
    """Writes normalized YOLO bounding box lines for one image."""
    yolo_lines = []
    for cat, box in boxes_with_cats:
        if cat not in CLASS_TO_ID:
            continue
        cid = CLASS_TO_ID[cat]
        xc, yc, nw, nh = convert_box_to_yolo(box, img_w, img_h)
        yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        split_counter[cat] += 1

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))
        if yolo_lines:
            f.write("\n")
    return len(yolo_lines) == 0


def render_paper_style(gray_img, rng, force_ruled=True):
    """
    Converts a clean black-on-white grayscale sketch into a realistic phone photo
    of a hand-drawn sketch on ruled notebook paper with ballpoint pen or pencil.
    """
    gray_arr = np.array(gray_img.convert("L"), dtype=np.float32)
    h, w = gray_arr.shape

    # Compute ink opacity mask (0.0 = blank paper, 1.0 = dark pen stroke)
    ink = np.clip((232.0 - gray_arr) / 165.0, 0.0, 1.0)

    # Slightly vary stroke thickness occasionally to match thin ballpoint pens
    if rng.random() < 0.35:
        ink = np.clip(ink * rng.uniform(0.75, 1.15), 0.0, 1.0)

    # Create realistic paper base tone (off-white / cool gray / warm cream)
    base_val = rng.uniform(215, 242)
    paper_rgb = np.zeros((h, w, 3), dtype=np.float32)
    paper_rgb[:, :, 0] = base_val + rng.uniform(-6, 6)
    paper_rgb[:, :, 1] = base_val + rng.uniform(-5, 5)
    paper_rgb[:, :, 2] = base_val + rng.uniform(-2, 10)

    # Add smooth uneven room lighting gradient (like a phone casting soft shadow)
    gx = np.linspace(rng.uniform(-16, 10), rng.uniform(-10, 16), w, dtype=np.float32)
    gy = np.linspace(rng.uniform(-14, 10), rng.uniform(-18, 12), h, dtype=np.float32)
    lighting = gy[:, None] + gx[None, :]
    paper_rgb += lighting[:, :, None]

    # Add fine paper texture noise
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    noise = np_rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
    paper_rgb += noise

    paper_pil = Image.fromarray(np.clip(paper_rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(paper_pil)

    # Draw horizontal ruled notebook lines (matches real student notebook paper)
    if force_ruled or rng.random() < 0.75:
        line_spacing = rng.randint(26, 38)
        y_offset = rng.randint(15, 45)
        slope = rng.uniform(-0.015, 0.015)  # Slight camera tilt on ruled lines
        rule_color = (
            rng.randint(165, 195),
            rng.randint(172, 202),
            rng.randint(185, 215),
        )
        for y0 in range(y_offset, h, line_spacing):
            y1 = int(y0 + slope * w)
            draw.line([(0, y0), (w, y1)], fill=rule_color, width=1)

        # Optional vertical pink/red notebook margin line
        if rng.random() < 0.25:
            mx = rng.randint(int(0.08 * w), int(0.14 * w))
            margin_color = (rng.randint(195, 220), rng.randint(155, 180), rng.randint(165, 185))
            draw.line([(mx, 0), (mx, h)], fill=margin_color, width=1)

    paper_arr = np.array(paper_pil, dtype=np.float32)

    # Choose realistic pen ink color: blue ballpoint, black gel pen, or dark pencil
    ink_roll = rng.random()
    if ink_roll < 0.55:
        # Blue ballpoint pen (most common in student notebooks)
        pen_color = np.array([
            rng.uniform(22, 58),
            rng.uniform(45, 95),
            rng.uniform(118, 178),
        ], dtype=np.float32)
    elif ink_roll < 0.85:
        # Black/dark charcoal pen
        v = rng.uniform(22, 58)
        pen_color = np.array([v, v + 2, v + 6], dtype=np.float32)
    else:
        # Graphite pencil
        v = rng.uniform(72, 112)
        pen_color = np.array([v, v, v + 4], dtype=np.float32)

    # Composite pen ink over the ruled paper background
    blended = paper_arr * (1.0 - ink[:, :, None]) + pen_color[None, None, :] * ink[:, :, None]
    out_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    # Slight soft camera focus blur (30% chance)
    if rng.random() < 0.30:
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=0.5))

    return out_img


def extract_wireframes_merged_crops():
    """
    Loads WireframesMerged.v3-version1.yolov8, deduplicates flipped Roboflow pairs
    by base image name, splits cleanly into train/val/test without leakage, and
    extracts tight grayscale crops for Button, Card, and Image.
    """
    crops_by_split = {
        "train": {"button": [], "card": [], "image": []},
        "val":   {"button": [], "card": [], "image": []},
        "test":  {"button": [], "card": [], "image": []},
    }

    if not os.path.exists(RAW_ROBOFLOW_DIR):
        print(f"WARNING: WireframesMerged directory not found at {RAW_ROBOFLOW_DIR}")
        return crops_by_split

    # 1. Deduplicate train folder by base image ID (before '.rf.')
    train_imgs = sorted(glob.glob(os.path.join(RAW_ROBOFLOW_DIR, "train", "images", "*")))
    base_to_img = {}
    for p in train_imgs:
        base_id = os.path.basename(p).split(".rf.")[0]
        if base_id not in base_to_img:
            base_to_img[base_id] = p

    unique_bases = sorted(base_to_img.keys())
    rng = random.Random(42)
    rng.shuffle(unique_bases)

    val_cut = int(len(unique_bases) * 0.85)
    split_assignments = []
    for base_id in unique_bases[:val_cut]:
        split_assignments.append(("train", base_to_img[base_id]))
    for base_id in unique_bases[val_cut:]:
        split_assignments.append(("val", base_to_img[base_id]))

    # 2. Add official test images strictly to 'test'
    test_imgs = sorted(glob.glob(os.path.join(RAW_ROBOFLOW_DIR, "test", "images", "*")))
    for p in test_imgs:
        split_assignments.append(("test", p))

    # 3. Extract tight component crops
    for split, img_path in split_assignments:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(os.path.dirname(os.path.dirname(img_path)), "labels", stem + ".txt")
        if not os.path.exists(lbl_path):
            continue

        with Image.open(img_path) as im:
            gray = im.convert("L")
            img_w, img_h = gray.size
            arr = np.array(gray)

        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                rf_cid = int(parts[0])
                if rf_cid not in ROBOFLOW_CLASS_MAP:
                    continue
                cat = ROBOFLOW_CLASS_MAP[rf_cid]

                xc, yc, nw, nh = map(float, parts[1:5])
                x1 = max(0, int((xc - nw / 2.0) * img_w) - 2)
                y1 = max(0, int((yc - nh / 2.0) * img_h) - 2)
                x2 = min(img_w, int((xc + nw / 2.0) * img_w) + 2)
                y2 = min(img_h, int((yc + nh / 2.0) * img_h) + 2)

                crop = arr[y1:y2, x1:x2]
                # Trim excessive pure-white margin around the component ink
                ink_mask = crop < 220
                if not np.any(ink_mask):
                    continue
                ys, xs = np.where(ink_mask)
                cy1 = max(0, int(ys.min()) - 3)
                cy2 = min(crop.shape[0], int(ys.max()) + 4)
                cx1 = max(0, int(xs.min()) - 3)
                cx2 = min(crop.shape[1], int(xs.max()) + 4)
                tight = crop[cy1:cy2, cx1:cx2]

                if tight.shape[1] >= 20 and tight.shape[0] >= 15:
                    crops_by_split[split][cat].append(tight)

    return crops_by_split


def paste_ink_crop(canvas_arr, crop_arr, x, y, target_w, target_h):
    """Pastes a grayscale ink crop onto canvas_arr using np.minimum so white stays transparent."""
    pil_crop = Image.fromarray(crop_arr, mode="L").resize(
        (max(1, int(target_w)), max(1, int(target_h))),
        Image.Resampling.BILINEAR,
    )
    resized = np.array(pil_crop, dtype=np.uint8)
    ch, cw = canvas_arr.shape
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(cw, x1 + resized.shape[1]), min(ch, y1 + resized.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    canvas_arr[y1:y2, x1:x2] = np.minimum(
        canvas_arr[y1:y2, x1:x2],
        resized[: y2 - y1, : x2 - x1],
    )


def draw_jittered_line(draw, x1, y1, x2, y2, rng, color=25, width=2, segments=5):
    """Draws a slightly wavy hand-sketched line between two points."""
    pts = []
    for i in range(segments + 1):
        t = i / segments
        px = x1 + (x2 - x1) * t
        py = y1 + (y2 - y1) * t
        if 0 < i < segments:
            px += rng.uniform(-1.6, 1.6)
            py += rng.uniform(-1.6, 1.6)
        pts.append((px, py))
    draw.line(pts, fill=color, width=width)


def draw_jittered_box(draw, x, y, w, h, rng, width=2):
    """Draws a hand-sketched rectangle (looks like pen drawing, not straight CAD)."""
    color = rng.randint(15, 55)
    # Slightly imperfect corners
    tl = (x + rng.uniform(-1, 2), y + rng.uniform(-1, 2))
    tr = (x + w + rng.uniform(-2, 1), y + rng.uniform(-1, 2))
    br = (x + w + rng.uniform(-2, 1), y + h + rng.uniform(-2, 1))
    bl = (x + rng.uniform(-1, 2), y + h + rng.uniform(-2, 1))
    draw_jittered_line(draw, *tl, *tr, rng, color=color, width=width)
    draw_jittered_line(draw, *tr, *br, rng, color=color, width=width)
    draw_jittered_line(draw, *br, *bl, rng, color=color, width=width)
    draw_jittered_line(draw, *bl, *tl, rng, color=color, width=width)


def draw_wavy_text_lines(draw, x, y, w, h, rng, n_lines=1, width=2, fonts=None, words=None):
    """Draws handwritten words or realistic wavy wireframe text lines strictly inside [x, y, w, h]."""
    color = rng.randint(20, 65)
    if words and fonts and rng.random() < 0.55:
        chosen = rng.choice(words)
        # Pick the largest font that fits cleanly inside (w - 8, h - 2)
        for font in sorted(fonts, key=lambda f: getattr(f, "size", 18), reverse=True):
            bbox = draw.textbbox((0, 0), chosen, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            if tw <= w - 8 and th <= h - 2:
                ty = y + max(0, (h - th) // 2 - bbox[1])
                draw.text((x + 4, ty), chosen, fill=color, font=font)
                return

    line_gap = max(10, h // max(1, n_lines))
    for li in range(n_lines):
        ly = y + 6 + li * line_gap
        if ly >= y + h - 3:
            break
        line_w = w * (rng.uniform(0.55, 0.92) if li == n_lines - 1 else rng.uniform(0.85, 0.98))
        pts = []
        steps = max(6, int(line_w // 14))
        for si in range(steps + 1):
            px = x + 3 + (line_w - 6) * (si / steps)
            py = ly + rng.uniform(-2.5, 2.5)
            pts.append((px, py))
        draw.line(pts, fill=color, width=width)


def draw_handdrawn_input(draw, x, y, w, h, rng, fonts):
    """Draws a realistic hand-sketched input field or search bar."""
    draw_jittered_box(draw, x, y, w, h, rng, width=rng.choice([2, 2, 3]))
    labels = ["Search...", "Email", "Username", "Password", "Enter name", "Phone"]
    if fonts and rng.random() < 0.60:
        font = fonts[0]
        draw.text((x + 10, y + max(3, (h - 18) // 2)), rng.choice(labels), fill=rng.randint(35, 80), font=font)
    else:
        # Placeholder squiggle inside box
        draw_wavy_text_lines(draw, x + 8, y + h // 3, int(w * 0.55), h // 2, rng, n_lines=1, width=2)

    # Optional magnifying glass icon on right side for search inputs
    if rng.random() < 0.30 and w > 140:
        cx = x + w - 18
        cy = y + h // 2
        draw.ellipse([cx - 6, cy - 6, cx + 4, cy + 4], outline=30, width=2)
        draw.line([cx + 3, cy + 3, cx + 8, cy + 8], fill=30, width=2)


def draw_handdrawn_button(draw, x, y, w, h, rng, fonts):
    """Fallback hand-sketched button (used alongside real WireframesMerged button crops)."""
    draw_jittered_box(draw, x, y, w, h, rng, width=rng.choice([2, 3]))
    words = ["Login", "Sign Up", "Submit", "Save", "Next", "Start", "Buy"]
    draw_wavy_text_lines(draw, x + 8, y + 4, w - 16, h - 8, rng, n_lines=1, width=2, fonts=fonts, words=words)


def place_crop_scaled(canvas_arr, crop_arr, box_x, box_y, max_w, max_h):
    """Fits crop_arr cleanly inside (max_w, max_h) while keeping aspect ratio, returning actual [x, y, w, h]."""
    ch, cw = crop_arr.shape
    scale = min(max_w / max(cw, 1), max_h / max(ch, 1))
    tw = max(24, int(cw * scale))
    th = max(18, int(ch * scale))
    px = int(box_x + (max_w - tw) / 2)
    py = int(box_y + (max_h - th) / 2)
    paste_ink_crop(canvas_arr, crop_arr, px, py, tw, th)
    return [px, py, tw, th]


def compose_wireframe_page(split, crops_pool, fonts, rng):
    """
    Composes one realistic full-page wireframe sketch combining:
      - Real hand-drawn Button, Card, Image crops from WireframesMerged
      - Hand-drawn Input fields, Headings, and Text blocks
    """
    # Mix portrait (like phone photo of notebook) and landscape layouts
    if rng.random() < 0.65:
        W, H = rng.choice([(640, 880), (680, 920), (640, 800)])
    else:
        W, H = rng.choice([(880, 640), (920, 680)])

    canvas = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(canvas)
    boxes = []

    pad_x = int(W * 0.06)
    usable_w = W - 2 * pad_x
    cur_y = int(H * 0.04)

    # --- SECTION 1: Top Navbar (Heading/Logo + Nav Text + 1-2 Buttons) ---
    nav_h = rng.randint(36, 48)
    logo_w = rng.randint(100, 150)
    draw_wavy_text_lines(
        draw, pad_x, cur_y, logo_w, nav_h, rng, n_lines=1, width=3,
        fonts=fonts, words=["MyApp", "DrawX", "Brand", "Site Name"]
    )
    boxes.append(("heading", [pad_x, cur_y, logo_w, nav_h]))

    # Top-right buttons (1 or 2 buttons like "Login", "Sign up")
    n_nav_btns = rng.choice([1, 2])
    btn_x_end = W - pad_x
    for bi in range(n_nav_btns):
        bw = rng.randint(78, 108)
        bh = rng.randint(30, 42)
        bx = btn_x_end - bw
        by = cur_y + 2
        if crops_pool["button"] and rng.random() < 0.70:
            crop = rng.choice(crops_pool["button"])
            # Place via PIL array helper after converting; draw placeholder via numpy below
            actual_box = place_crop_in_pil(canvas, crop, bx, by, bw, bh)
            draw = ImageDraw.Draw(canvas)
            boxes.append(("button", actual_box))
        else:
            draw_handdrawn_button(draw, bx, by, bw, bh, rng, fonts)
            boxes.append(("button", [bx, by, bw, bh]))
        btn_x_end = bx - 10

    # Nav links between logo and buttons (if space allows)
    nav_space = btn_x_end - (pad_x + logo_w + 20)
    if nav_space > 120:
        nw = min(nav_space - 10, rng.randint(140, 250))
        nx = pad_x + logo_w + (nav_space - nw) // 2
        draw_wavy_text_lines(
            draw, nx, cur_y + 6, nw, 30, rng, n_lines=1, width=2,
            fonts=fonts, words=["Home  About  Help", "Home  Menu  Info", "About  Plans"]
        )
        boxes.append(("text", [nx, cur_y + 4, nw, 32]))

    cur_y += nav_h + rng.randint(18, 28)

    # Choose layout archetype cleanly
    template = rng.choice(["landing", "form", "cards_grid", "article"])

    if template == "landing":
        # Hero row: Left heading + text + button, Right image (or big card)
        hero_h = int(H * rng.uniform(0.20, 0.27))
        left_w = int(usable_w * 0.52)
        right_w = usable_w - left_w - 18

        hh = rng.randint(30, 42)
        draw_wavy_text_lines(
            draw, pad_x, cur_y, left_w, hh, rng, n_lines=1, width=3,
            fonts=fonts, words=["Welcome Here", "Build Faster", "Transform Today"]
        )
        boxes.append(("heading", [pad_x, cur_y, left_w, hh]))

        th = rng.randint(44, 72)
        ty = cur_y + hh + 10
        draw_wavy_text_lines(draw, pad_x, ty, left_w, th, rng, n_lines=3, width=2)
        boxes.append(("text", [pad_x, ty, left_w, th]))

        by = ty + th + 12
        bw, bh = rng.randint(110, 150), rng.randint(36, 48)
        if crops_pool["button"] and rng.random() < 0.75:
            actual_box = place_crop_in_pil(canvas, rng.choice(crops_pool["button"]), pad_x, by, bw, bh)
            draw = ImageDraw.Draw(canvas)
            boxes.append(("button", actual_box))
        else:
            draw_handdrawn_button(draw, pad_x, by, bw, bh, rng, fonts)
            boxes.append(("button", [pad_x, by, bw, bh]))

        # Hero Image on right
        if crops_pool["image"]:
            actual_box = place_crop_in_pil(
                canvas, rng.choice(crops_pool["image"]),
                pad_x + left_w + 18, cur_y, right_w, hero_h
            )
            draw = ImageDraw.Draw(canvas)
            boxes.append(("image", actual_box))

        cur_y += max(hero_h, (by + bh) - cur_y) + rng.randint(22, 34)

    elif template == "form":
        # Centered or left-aligned form with multiple INPUT fields + SUBMIT button
        fw = min(int(usable_w * 0.78), 420)
        fx = pad_x + (usable_w - fw) // 2

        hh = rng.randint(30, 40)
        draw_wavy_text_lines(
            draw, fx, cur_y, int(fw * 0.7), hh, rng, n_lines=1, width=3,
            fonts=fonts, words=["Sign In", "Create Account", "Search Records", "Contact Us"]
        )
        boxes.append(("heading", [fx, cur_y, int(fw * 0.7), hh]))
        cur_y += hh + 16

        n_inputs = rng.randint(2, 4)
        for _ in range(n_inputs):
            if cur_y + 52 > H - 110:
                break
            ih = rng.randint(36, 46)
            iw = int(fw * rng.uniform(0.85, 1.0))
            draw_handdrawn_input(draw, fx, cur_y, iw, ih, rng, fonts)
            boxes.append(("input", [fx, cur_y, iw, ih]))
            cur_y += ih + rng.randint(14, 22)

        # Submit button below inputs
        bw, bh = rng.randint(120, 170), rng.randint(38, 50)
        if crops_pool["button"] and rng.random() < 0.75:
            actual_box = place_crop_in_pil(canvas, rng.choice(crops_pool["button"]), fx, cur_y, bw, bh)
            draw = ImageDraw.Draw(canvas)
            boxes.append(("button", actual_box))
        else:
            draw_handdrawn_button(draw, fx, cur_y, bw, bh, rng, fonts)
            boxes.append(("button", [fx, cur_y, bw, bh]))
        cur_y += bh + rng.randint(24, 36)

    elif template == "cards_grid":
        # Search input bar + button row at top
        search_w = int(usable_w * 0.68)
        search_h = rng.randint(36, 44)
        draw_handdrawn_input(draw, pad_x, cur_y, search_w, search_h, rng, fonts)
        boxes.append(("input", [pad_x, cur_y, search_w, search_h]))

        bw = usable_w - search_w - 14
        if bw >= 75:
            if crops_pool["button"] and rng.random() < 0.75:
                actual_box = place_crop_in_pil(
                    canvas, rng.choice(crops_pool["button"]),
                    pad_x + search_w + 14, cur_y, min(bw, 130), search_h + 4
                )
                draw = ImageDraw.Draw(canvas)
                boxes.append(("button", actual_box))
            else:
                draw_handdrawn_button(draw, pad_x + search_w + 14, cur_y, min(bw, 130), search_h, rng, fonts)
                boxes.append(("button", [pad_x + search_w + 14, cur_y, min(bw, 130), search_h]))
        cur_y += search_h + rng.randint(22, 32)

    else:  # article
        # Wide banner image + heading + paragraph text
        banner_h = int(H * rng.uniform(0.22, 0.30))
        if crops_pool["image"]:
            actual_box = place_crop_in_pil(
                canvas, rng.choice(crops_pool["image"]),
                pad_x, cur_y, usable_w, banner_h
            )
            draw = ImageDraw.Draw(canvas)
            boxes.append(("image", actual_box))
            cur_y += actual_box[3] + 18

        hh = rng.randint(28, 38)
        hw = int(usable_w * 0.72)
        draw_wavy_text_lines(
            draw, pad_x, cur_y, hw, hh, rng, n_lines=1, width=3,
            fonts=fonts, words=["Featured Story", "Project Overview", "Latest Updates"]
        )
        boxes.append(("heading", [pad_x, cur_y, hw, hh]))
        cur_y += hh + 12

        th = rng.randint(52, 82)
        draw_wavy_text_lines(draw, pad_x, cur_y, usable_w, th, rng, n_lines=3, width=2)
        boxes.append(("text", [pad_x, cur_y, usable_w, th]))
        cur_y += th + 20

    # --- SECTION 2: Cards Row / Grid (Real WireframesMerged Card & Image crops!) ---
    remaining_h = H - cur_y - int(H * 0.05)
    if remaining_h > 130 and crops_pool["card"]:
        # Optional section heading above cards
        sh_h = rng.randint(24, 34)
        sh_w = rng.randint(150, 260)
        draw_wavy_text_lines(
            draw, pad_x, cur_y, sh_w, sh_h, rng, n_lines=1, width=3,
            fonts=fonts, words=["Choose Style", "Features", "Our Plans", "Highlights"]
        )
        boxes.append(("heading", [pad_x, cur_y, sh_w, sh_h]))
        cur_y += sh_h + 14
        remaining_h = H - cur_y - int(H * 0.05)

        n_rows = 2 if remaining_h > 310 else 1
        row_h = min(195, (remaining_h - (n_rows - 1) * 18) // n_rows)
        for _ in range(n_rows):
            n_cols = rng.choice([2, 3, 4]) if W >= 620 else 2
            gap = 14
            col_w = (usable_w - (n_cols - 1) * gap) // n_cols
            for ci in range(n_cols):
                cx = pad_x + ci * (col_w + gap)
                use_img = (template == "cards_grid" and crops_pool["image"] and rng.random() < 0.35)
                if use_img:
                    actual_box = place_crop_in_pil(canvas, rng.choice(crops_pool["image"]), cx, cur_y, col_w, row_h)
                    draw = ImageDraw.Draw(canvas)
                    boxes.append(("image", actual_box))
                else:
                    actual_box = place_crop_in_pil(canvas, rng.choice(crops_pool["card"]), cx, cur_y, col_w, row_h)
                    draw = ImageDraw.Draw(canvas)
                    boxes.append(("card", actual_box))
            cur_y += row_h + 18

    # Optional bottom CTA button or input if room remains
    if H - cur_y > 70 and rng.random() < 0.65:
        bw, bh = rng.randint(120, 170), rng.randint(36, 48)
        bx = pad_x + (usable_w - bw) // 2
        if crops_pool["button"] and rng.random() < 0.70:
            actual_box = place_crop_in_pil(canvas, rng.choice(crops_pool["button"]), bx, cur_y, bw, bh)
            boxes.append(("button", actual_box))
        else:
            draw_handdrawn_button(draw, bx, cur_y, bw, bh, rng, fonts)
            boxes.append(("button", [bx, cur_y, bw, bh]))

    return canvas, boxes


def place_crop_in_pil(pil_canvas, crop_arr, x, y, max_w, max_h):
    """Helper to paste a crop into a PIL L image and return exact [x, y, w, h]."""
    arr = np.array(pil_canvas, dtype=np.uint8)
    actual_box = place_crop_scaled(arr, crop_arr, x, y, max_w, max_h)
    pil_canvas.paste(Image.fromarray(arr, mode="L"))
    return actual_box


def save_visual_sample(rgb_img, boxes_with_cats, out_path):
    """Draws colored ground truth boxes on an image so we can inspect dataset quality."""
    vis = rgb_img.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    for cat, (x, y, w, h) in boxes_with_cats:
        color = CLASS_COLORS.get(cat, (0, 0, 0))
        draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
        tag = cat.upper()
        tw = len(tag) * 7 + 4
        ty = max(0, y - 13)
        draw.rectangle([x, ty, x + tw, y], fill=color)
        draw.text((x + 2, ty), tag, fill=(255, 255, 255))
    vis.save(out_path)


def main():
    print("=" * 68)
    print(" STEP 3: PREPARING CLEAN MERGED & PAPER-REALISTIC YOLO DATASET ")
    print("=" * 68)

    if not os.path.exists(ANNOTATIONS_FILE):
        print("ERROR: annotations.json not found! Run step 2 first.")
        return

    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        master_data = json.load(f)

    reset_yolo_directory()
    rng = random.Random(42)
    fonts = load_handwriting_fonts()

    # ------------------------------------------------------------------
    # PART 1: Stanford Sketch2Code (70/15/15 split by webpage ID)
    # ------------------------------------------------------------------
    pages_to_sketches = {}
    for sketch_name, sample_data in master_data.items():
        pid = sample_data["page_id"]
        pages_to_sketches.setdefault(pid, []).append(sketch_name)

    all_page_ids = sorted(pages_to_sketches.keys())
    rng.shuffle(all_page_ids)

    n_total = len(all_page_ids)
    n_train = int(n_total * TRAIN_RATIO)
    n_val   = int(n_total * VAL_RATIO)

    train_pages = set(all_page_ids[:n_train])
    val_pages   = set(all_page_ids[n_train : n_train + n_val])

    splits = ["train", "val", "test"]
    split_image_counts = Counter()
    split_box_counts = {s: Counter() for s in splits}
    empty_label_count = 0
    stanford_train_items = []

    for sketch_name, sample_data in master_data.items():
        pid = sample_data["page_id"]
        img_w, img_h = sample_data["image_size"]
        anns = sample_data["annotations"]

        if pid in train_pages:
            split = "train"
        elif pid in val_pages:
            split = "val"
        else:
            split = "test"

        src_img = os.path.join(RAW_STANFORD_DIR, sketch_name)
        if not os.path.exists(src_img):
            continue

        dst_img = os.path.join(YOLO_DIR, "images", split, sketch_name)
        shutil.copy2(src_img, dst_img)
        split_image_counts[split] += 1

        boxes_cats = [(a["category"], a["box"]) for a in anns if a["category"] in CLASS_TO_ID]
        txt_name = os.path.splitext(sketch_name)[0] + ".txt"
        dst_txt = os.path.join(YOLO_DIR, "labels", split, txt_name)
        if write_yolo_label_file(dst_txt, boxes_cats, img_w, img_h, split_box_counts[split]):
            empty_label_count += 1

        if split == "train" and boxes_cats:
            stanford_train_items.append((src_img, sketch_name, img_w, img_h, boxes_cats))

    # Add realistic ruled-paper versions of Stanford train sketches
    paper_candidates = list(stanford_train_items)
    rng.shuffle(paper_candidates)
    for src_img, sketch_name, img_w, img_h, boxes_cats in paper_candidates[:STANFORD_PAPER_COPIES_TRAIN]:
        with Image.open(src_img) as im:
            paper_img = render_paper_style(im, rng, force_ruled=True)
        stem = os.path.splitext(sketch_name)[0] + "_paper"
        out_img_path = os.path.join(YOLO_DIR, "images", "train", stem + ".jpg")
        out_txt_path = os.path.join(YOLO_DIR, "labels", "train", stem + ".txt")
        paper_img.save(out_img_path, quality=rng.randint(84, 94))
        write_yolo_label_file(out_txt_path, boxes_cats, img_w, img_h, split_box_counts["train"])
        split_image_counts["train"] += 1

    print(f"Stanford base + paper copies added. Current counts: {dict(split_image_counts)}")

    # ------------------------------------------------------------------
    # PART 2: WireframesMerged Crops + Full-Page Wireframe Composer
    # ------------------------------------------------------------------
    crops_by_split = extract_wireframes_merged_crops()
    print("Extracted WireframesMerged crops:")
    for sp in splits:
        summary = {k: len(v) for k, v in crops_by_split[sp].items()}
        print(f"  {sp.upper():<5}: {summary}")

    samples_saved = 0
    for split in splits:
        n_pages = COMPOSED_COUNTS[split]
        pool = crops_by_split[split]
        for idx in range(n_pages):
            gray_page, boxes_cats = compose_wireframe_page(split, pool, fonts, rng)
            w, h = gray_page.size

            # 60% ruled notebook paper with blue/black pen, 40% clean off-white paper
            use_paper = rng.random() < 0.60
            if use_paper:
                out_rgb = render_paper_style(gray_page, rng, force_ruled=True)
            else:
                out_rgb = gray_page.convert("RGB")

            stem = f"composed_{split}_{idx:04d}"
            out_img_path = os.path.join(YOLO_DIR, "images", split, stem + ".jpg")
            out_txt_path = os.path.join(YOLO_DIR, "labels", split, stem + ".txt")
            out_rgb.save(out_img_path, quality=rng.randint(85, 95))
            write_yolo_label_file(out_txt_path, boxes_cats, w, h, split_box_counts[split])
            split_image_counts[split] += 1

            if split == "train" and samples_saved < 12:
                sample_path = os.path.join(SAMPLES_DIR, f"sample_{samples_saved:02d}_{stem}.jpg")
                save_visual_sample(out_rgb, boxes_cats, sample_path)
                samples_saved += 1

    # ------------------------------------------------------------------
    # PART 3: Write Updated 6-Class dataset.yaml
    # ------------------------------------------------------------------
    yaml_path = os.path.join(YOLO_DIR, "dataset.yaml")
    abs_yolo_path = YOLO_DIR.replace("\\", "/")

    yaml_content = f"""# DrawX UI Detection Dataset Configuration (Merged + Paper Realistic)
path: {abs_yolo_path}
train: images/train
val:   images/val
test:  images/test

nc: {len(CLASSES)}
names:
"""
    for class_id, class_name in enumerate(CLASSES):
        yaml_content += f"  {class_id}: {class_name}\n"

    with open(yaml_path, "w", encoding="utf-8") as f_yaml:
        f_yaml.write(yaml_content)

    # ------------------------------------------------------------------
    # PART 4: Summary Report
    # ------------------------------------------------------------------
    print("\n" + "=" * 68)
    print(" MERGED YOLO DATASET PREPARED SUCCESSFULLY! ")
    print("=" * 68)
    print(f"Dataset location : {YOLO_DIR}")
    print(f"Visual samples   : {SAMPLES_DIR}")
    print(f"Empty label files: {empty_label_count}")
    print("\nImage counts per split:")
    for split in splits:
        print(f"  {split.upper():<6}: {split_image_counts[split]:>4} images")

    print("\nBox counts per class:")
    header = f"  {'Class':<12} | {'Train':>6} | {'Val':>6} | {'Test':>6} | {'Total':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    grand_total = 0
    for cat in CLASSES:
        tr = split_box_counts["train"][cat]
        va = split_box_counts["val"][cat]
        te = split_box_counts["test"][cat]
        tot = tr + va + te
        grand_total += tot
        print(f"  {cat:<12} | {tr:>6} | {va:>6} | {te:>6} | {tot:>6}")
    print("  " + "-" * (len(header) - 2))
    print(
        f"  {'TOTAL':<12} | {sum(split_box_counts['train'].values()):>6} | "
        f"{sum(split_box_counts['val'].values()):>6} | "
        f"{sum(split_box_counts['test'].values()):>6} | {grand_total:>6}"
    )
    print("=" * 68)


if __name__ == "__main__":
    main()
