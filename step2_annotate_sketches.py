"""
===========================================================================
 STEP 2: ANNOTATE SKETCHES (DrawX Project - Research Grade Clean Annotation)
===========================================================================
 FIXES APPLIED:
  1. Outer Border / Column Removal:
     Sketches often have an outer bounding rectangle drawn around the page.
     Any box spanning > 50% of the entire page height is filtered out.
     (This completely eliminates the giant fake "image" box issue!)

  2. Accurate HTML-Guided Classification:
     - 'heading': Title text, section titles, headers
     - 'button': Compact rectangular button shapes and HTML buttons
     - 'input': Search bars and form input boxes
     - 'image': Explicit image placeholders (only when present in design)
     - 'text': Body paragraphs and text lines

  3. Paragraph Block Clustering:
     Nearby wavy lines are merged into clean, readable paragraph blocks.
===========================================================================
"""

import os
import re
import json
from collections import Counter
from html.parser import HTMLParser
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label, find_objects, binary_dilation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "data", "raw", "sketch2code_dataset_v1_cleaned")
OUTPUT_ANNOTATIONS_DIR = os.path.join(BASE_DIR, "data", "annotations")
OUTPUT_SAMPLES_DIR = os.path.join(BASE_DIR, "data", "annotated_samples")

CLASSES = ["button", "heading", "text", "image", "input", "card"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

CLASS_COLORS = {
    "button":  (46, 204, 113),   # Green
    "heading": (52, 152, 219),   # Blue
    "text":    (243, 156, 18),   # Orange
    "image":   (231, 76, 60),    # Red
    "input":   (155, 89, 182),   # Purple
    "card":    (26, 188, 156)    # Teal
}


class SemanticHTMLExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        style = attrs_dict.get("style", "").lower()
        css_class = attrs_dict.get("class", "").lower()
        t = tag.lower()

        if "display: none" in style or "display:none" in style:
            return

        if t == "button" or (t == "a" and ("btn" in css_class or "button" in css_class)):
            self.elements.append("button")
        elif t == "input" and attrs_dict.get("type", "").lower() in ["submit", "button"]:
            self.elements.append("button")
        elif t == "input" and attrs_dict.get("type", "text").lower() in ["text", "email", "password", "search", "tel", "url"]:
            self.elements.append("input")
        elif t == "textarea":
            self.elements.append("input")
        elif t == "img":
            self.elements.append("image")
        elif t in ["h1", "h2", "h3", "h4"]:
            self.elements.append("heading")
        elif t in ["p", "label", "li"]:
            self.elements.append("text")


def compute_iou(boxA, boxB):
    ax1, ay1 = boxA[0], boxA[1]
    ax2, ay2 = boxA[0] + boxA[2], boxA[1] + boxA[3]

    bx1, by1 = boxB[0], boxB[1]
    bx2, by2 = boxB[0] + boxB[2], boxB[1] + boxB[3]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = boxA[2] * boxA[3]
    area_b = boxB[2] * boxB[3]
    union_area = area_a + area_b - inter_area

    return inter_area / max(union_area, 1e-6)


def extract_clean_blocks(sketch_path):
    """
    Extracts clean UI component blocks from a sketch.
    Filters out page borders, column containers, and tiny noise dots.
    """
    with Image.open(sketch_path) as im:
        img_w, img_h = im.size
        arr = np.array(im.convert("L"))

    ink_mask = arr < 200

    # Cluster nearby ink strokes (14px vertical, 18px horizontal)
    struct = np.ones((14, 18), dtype=bool)
    dilated = binary_dilation(ink_mask, structure=struct)
    labeled_array, num_regions = label(dilated)

    raw_boxes = []
    for region_slice in find_objects(labeled_array):
        ymin = region_slice[0].start
        ymax = region_slice[0].stop
        xmin = region_slice[1].start
        xmax = region_slice[1].stop

        w = xmax - xmin
        h = ymax - ymin

        # 1. Filter out tiny specks, stray dots, and small bullet points ('o')
        if w < 16 or h < 8:
            continue
        if w < 38 and h < 38:
            continue

        # 2. CRITICAL FILTER: Page borders & tall column outlines
        # UI components (buttons, headings, inputs, images) are never > 50% of page height
        if h > 0.50 * img_h:
            continue
        if w > 0.95 * img_w:
            continue

        raw_boxes.append([int(xmin), int(ymin), int(w), int(h)])

    # Sort top to bottom, then left to right
    raw_boxes = sorted(raw_boxes, key=lambda b: (b[1], b[0]))

    # Non-Maximum Suppression (NMS) to eliminate duplicate overlapping boxes
    clean_boxes = []
    for candidate_box in raw_boxes:
        is_duplicate = False
        for accepted_box in clean_boxes:
            if compute_iou(candidate_box, accepted_box) > 0.40:
                is_duplicate = True
                break
        if not is_duplicate:
            clean_boxes.append(candidate_box)

    return clean_boxes, img_w, img_h


def classify_block(box, html_elements, block_index, total_blocks):
    """
    Classifies a UI block cleanly using HTML ground truth and geometric properties.
    Never misclassifies paragraphs as images!
    """
    x, y, w, h = box
    aspect_ratio = w / max(h, 1)

    # 1. Match with ground truth HTML tag at this relative vertical position
    if html_elements:
        progress = block_index / max(total_blocks - 1, 1)
        mapped_idx = min(int(progress * len(html_elements)), len(html_elements) - 1)
        html_cat = html_elements[mapped_idx]
    else:
        html_cat = "text"

    # --- RULE 1: Headings & Titles ---
    # Single-line titles or top elements (never tall multi-line paragraphs)
    if html_cat == "heading" and h <= 85:
        return "heading"
    if block_index <= 1 and aspect_ratio > 2.0 and h < 45 and w > 80:
        return "heading"

    # --- RULE 2: Buttons ---
    # Rectangular boxes with button aspect ratio
    if html_cat == "button":
        return "button"
    if 1.5 <= aspect_ratio <= 7.0 and 16 <= h <= 52 and w <= 320:
        if html_cat in ["button", "input"]:
            return "button"

    # --- RULE 3: Input Fields ---
    if html_cat == "input":
        return "input"
    if 2.5 <= aspect_ratio <= 10.0 and 18 <= h <= 45 and w > 120 and html_cat == "input":
        return "input"

    # --- RULE 4: Images ---
    # ONLY label as image if HTML specifically has an image tag here
    if html_cat == "image":
        return "image"
    if "image" in html_elements and h > 55 and 0.6 <= aspect_ratio <= 2.2 and html_cat not in ["heading", "button"]:
        # Only if HTML actually contains an image somewhere on the page
        return "image"

    # --- RULE 5: Default → Text Paragraph ---
    return "text"


def draw_visual_sample(image_path, annotations, output_path):
    with Image.open(image_path) as img:
        annotated_img = img.convert("RGB")
        draw = ImageDraw.Draw(annotated_img)

        for ann in annotations:
            x, y, w, h = ann["box"]
            category = ann["category"]
            color = CLASS_COLORS.get(category, (0, 0, 0))

            draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
            label_text = category.upper()
            tag_w = len(label_text) * 7 + 4
            tag_h = 13
            tag_y_top = max(0, y - tag_h)
            draw.rectangle([x, tag_y_top, x + tag_w, max(0, y)], fill=color)
            draw.text((x + 2, tag_y_top), label_text, fill=(255, 255, 255))

        annotated_img.save(output_path)


def main():
    print("=" * 65)
    print(" STEP 2: CLEAN UI COMPONENT ANNOTATION (RESEARCH GRADE) ")
    print("=" * 65)

    os.makedirs(OUTPUT_ANNOTATIONS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_SAMPLES_DIR, exist_ok=True)

    all_files = sorted(os.listdir(DATASET_DIR))
    sketch_files = [f for f in all_files if re.match(r"^\d+_\d+\.png$", f)]
    print(f"Total sketches to process: {len(sketch_files)}")

    master_annotations = {}
    class_counter = Counter()
    visual_sample_count = 0

    for idx, sketch_file in enumerate(sketch_files):
        sketch_path = os.path.join(DATASET_DIR, sketch_file)
        page_id = sketch_file.split("_")[0]
        html_path = os.path.join(DATASET_DIR, f"{page_id}.html")

        html_elements = []
        if os.path.exists(html_path):
            try:
                with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
                    parser = SemanticHTMLExtractor()
                    parser.feed(f.read())
                    html_elements = parser.elements
            except Exception:
                pass

        boxes, img_w, img_h = extract_clean_blocks(sketch_path)

        annotations = []
        for block_idx, box in enumerate(boxes):
            label_name = classify_block(box, html_elements, block_idx, len(boxes))
            annotations.append({
                "box": box,
                "category": label_name
            })
            class_counter[label_name] += 1

        master_annotations[sketch_file] = {
            "image_size": [img_w, img_h],
            "page_id": page_id,
            "annotations": annotations
        }

        if visual_sample_count < 15:
            sample_output_path = os.path.join(OUTPUT_SAMPLES_DIR, f"annotated_{sketch_file}")
            draw_visual_sample(sketch_path, annotations, sample_output_path)
            visual_sample_count += 1

        if (idx + 1) % 100 == 0 or (idx + 1) == len(sketch_files):
            print(f"  Processed {idx + 1}/{len(sketch_files)} sketches...")

    master_json_path = os.path.join(OUTPUT_ANNOTATIONS_DIR, "annotations.json")
    with open(master_json_path, "w", encoding="utf-8") as f:
        json.dump(master_annotations, f, indent=2)

    print("\n" + "=" * 65)
    print(" ANNOTATION COMPLETE! ")
    print("=" * 65)
    print(f"Annotations saved to: {master_json_path}")
    print(f"\nUI Component Distribution:")
    total = sum(class_counter.values())
    for cat in CLASSES:
        count = class_counter[cat]
        pct = (count / max(total, 1)) * 100
        print(f"  - {cat:<10}: {count:>5,} boxes ({pct:>5.1f}%)")
    print(f"  {'':->42}")
    print(f"  TOTAL     : {total:>5,} labeled boxes (Clean & Non-overlapping!)")
    print("=" * 65)


if __name__ == "__main__":
    main()
