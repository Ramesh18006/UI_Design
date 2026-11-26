"""
===========================================================================
 DRAWX: INTERACTIVE HUMAN-AI INTERACTION (HAI) STUDIO (Gradio App)
===========================================================================
 Demonstrates the core Human-in-the-Loop (HAI) workflow:
   Step 1: Student uploads a hand-drawn sketch photo.
   Step 2: AI Detect & Read -> YOLO finds shapes + Gemini reads handwriting.
   Step 3: Human Reviews & Edits -> Student fixes any component type or
           handwriting text in the interactive table before code generation.
   Step 4: Generate Live UI -> Produces responsive HTML + Tailwind CSS with
           an instant live preview and one-click code download.

 Run:
   python app.py
===========================================================================
"""

import os
import json
import html
import tempfile
import gradio as gr

from step5_sketch_to_ui import (
    detect_ui_components,
    read_handwriting_and_refine,
    generate_html_from_components,
    draw_numbered_boxes,
    CLASS_COLORS,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GENERATED_DIR = os.path.join(BASE_DIR, "data", "prepared", "generated_ui")

TABLE_HEADERS = ["ID", "Type", "Handwritten Text", "Source", "Box [x1,y1,x2,y2]"]
VALID_TYPES = sorted(CLASS_COLORS.keys())


def components_to_table(components):
    """Converts list of component dicts into rows for Gradio Dataframe."""
    rows = []
    for c in components:
        rows.append([
            int(c.get("id", 0)),
            str(c.get("type", "text")),
            str(c.get("text", "")),
            str(c.get("source", "YOLO")),
            json.dumps(c.get("box", [0, 0, 0, 0])),
        ])
    return rows


def table_to_components(table_data):
    """Converts human-edited Gradio Dataframe back into component dicts."""
    if table_data is None:
        return []

    # Gradio 6 returns either a pandas DataFrame or list of lists depending on config
    if hasattr(table_data, "values"):
        rows = table_data.values.tolist()
    else:
        rows = list(table_data)

    components = []
    for idx, row in enumerate(rows, start=1):
        if len(row) < 5:
            continue
        raw_id, raw_type, raw_text, raw_source, raw_box = row[:5]

        # Skip completely empty added rows
        if not str(raw_type).strip() and not str(raw_text).strip():
            continue

        ctype = str(raw_type).strip().lower()
        if ctype not in VALID_TYPES:
            ctype = "card"

        try:
            box = json.loads(str(raw_box))
            if not (isinstance(box, list) and len(box) == 4):
                box = [0, idx * 40, 200, idx * 40 + 35]
        except Exception:
            box = [0, idx * 40, 200, idx * 40 + 35]

        try:
            comp_id = int(raw_id)
        except Exception:
            comp_id = idx

        components.append({
            "id": comp_id,
            "type": ctype,
            "text": str(raw_text).strip(),
            "source": str(raw_source).strip() or "Human",
            "box": [int(v) for v in box],
        })
    return components


def wrap_html_for_iframe(raw_html):
    """Renders full HTML+Tailwind safely inside an isolated iframe preview."""
    escaped = html.escape(raw_html, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%; height:640px; border:1px solid #cbd5e1; border-radius:12px; background:white;">'
        f"</iframe>"
    )


def step_analyze_sketch(image, conf_threshold, ocr_mode):
    """Runs YOLO detection + selected OCR engine (Auto / EasyOCR / Gemini / None)."""
    if image is None:
        return None, [], "Please upload a wireframe sketch image first."

    annotated_img, detections = detect_ui_components(image, conf=conf_threshold)
    annotated_img, final_components, status_msg = read_handwriting_and_refine(
        image, detections, ocr_mode=ocr_mode
    )
    return annotated_img, components_to_table(final_components), status_msg


def step_refresh_boxes(image, table_data):
    """Updates visual box labels if the human changed types in the table."""
    if image is None:
        return None
    components = table_to_components(table_data)
    return draw_numbered_boxes(image.convert("RGB"), components)


def step_generate_ui(image, table_data, use_gemini_polish):
    """Generates clean HTML + Tailwind CSS strictly from the human-confirmed table."""
    components = table_to_components(table_data)
    if not components:
        empty_msg = "<!-- No components confirmed yet. Click '1. Detect & Read Sketch' first! -->"
        return empty_msg, wrap_html_for_iframe("<p style='padding:24px;font-family:sans-serif'>No components yet.</p>"), None, "Add or detect at least 1 component first."

    html_code, gen_msg = generate_html_from_components(
        components,
        original_image=image,
        use_gemini_polish=use_gemini_polish,
    )

    os.makedirs(GENERATED_DIR, exist_ok=True)
    out_file = os.path.join(GENERATED_DIR, "drawx_studio_output.html")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(html_code)

    return html_code, wrap_html_for_iframe(html_code), out_file, gen_msg


with gr.Blocks(title="DrawX — Human-AI Sketch to UI Studio") as demo:
    gr.Markdown(
        """
        # DrawX — Human-AI Sketch to UI Studio
        **Hybrid HAI Pipeline:** **Custom YOLOv8** (finds UI boxes) + **Gemini Flash Vision** (reads handwriting) + **Human-in-the-Loop Verification** → **Clean HTML + Tailwind CSS**
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload Paper Sketch")
            input_image = gr.Image(type="pil", label="Hand-Drawn Wireframe Photo")
            conf_slider = gr.Slider(
                minimum=0.05, maximum=0.60, value=0.15, step=0.05,
                label="YOLO Sensitivity (lower finds more faint pencil/pen lines)"
            )
            ocr_mode_radio = gr.Radio(
                choices=[
                    ("Auto (Gemini + Local EasyOCR Fallback)", "auto"),
                    ("Local EasyOCR Only (Offline & Unlimited)", "easyocr"),
                    ("Gemini Flash Vision Only (Cloud)", "gemini"),
                    ("None (YOLO Shapes Only)", "none"),
                ],
                value="auto",
                label="Handwriting OCR Engine",
            )
            analyze_btn = gr.Button("1. Detect & Read Sketch", variant="primary")
            status_box = gr.Textbox(label="AI Status", interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("### 2. AI Detections (Numbered)")
            annotated_output = gr.Image(type="pil", label="Detected UI Components")

    gr.Markdown(
        """
        ### 3. Human-in-the-Loop Review & Edit
        *Check the table below — click any cell in **Type** (`button`, `heading`, `text`, `image`, `input`, `card`) or **Handwritten Text** to correct the AI before generating code!*
        """
    )

    components_table = gr.Dataframe(
        headers=TABLE_HEADERS,
        datatype=["number", "str", "str", "str", "str"],
        interactive=True,
        wrap=True,
        label="Detected UI Elements (Editable by Human)",
    )

    with gr.Row():
        refresh_btn = gr.Button("Update Box Labels Preview")
        polish_chk = gr.Checkbox(value=True, label="Use Gemini Tailwind Polish (uncheck for offline row layout)")
        generate_btn = gr.Button("2. Generate Live UI Code", variant="primary")

    gen_status = gr.Textbox(label="Code Generation Status", interactive=False)

    with gr.Tabs():
        with gr.Tab("Live Webpage Preview"):
            live_preview = gr.HTML(label="Rendered Tailwind UI")
        with gr.Tab("HTML + Tailwind CSS Code"):
            code_output = gr.Code(language="html", label="Generated Code (Copy & Use)")
            download_file = gr.File(label="Download HTML File")

    analyze_btn.click(
        fn=step_analyze_sketch,
        inputs=[input_image, conf_slider, ocr_mode_radio],
        outputs=[annotated_output, components_table, status_box],
    )

    refresh_btn.click(
        fn=step_refresh_boxes,
        inputs=[input_image, components_table],
        outputs=[annotated_output],
    )

    generate_btn.click(
        fn=step_generate_ui,
        inputs=[input_image, components_table, polish_chk],
        outputs=[code_output, live_preview, download_file, gen_status],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
