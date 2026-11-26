"""
===========================================================================
 STEP 4 (VERIFY): CHECK & TEST DRAWX UI DETECTION MODEL
===========================================================================
 USAGE:
  1. Full test evaluation:
     python step4_verify_model.py --eval

  2. Test on any sketch or phone camera photo:
     python step4_verify_model.py --image path/to/sketch.jpg --conf 0.20
===========================================================================
"""

import os
import argparse
import glob
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_WEIGHTS = os.path.join(BASE_DIR, "data", "prepared", "models", "drawx_detector", "weights", "best.pt")
YAML_PATH = os.path.join(BASE_DIR, "data", "prepared", "yolo", "dataset.yaml")
CLASS_NAMES = ["button", "heading", "text", "image", "input", "card"]


def run_full_evaluation(model):
    print(f"\nRunning full evaluation on unseen test sketches...")
    print(f"Config: {YAML_PATH}")
    print("-" * 65)

    metrics = model.val(
        data     = YAML_PATH,
        split    = "test",
        project  = os.path.join(BASE_DIR, "data", "prepared", "models"),
        name     = "eval_results",
        exist_ok = True,
        verbose  = True,
    )

    print("\n" + "=" * 65)
    print(" OVERALL TEST METRICS ")
    print("=" * 65)
    print(f"  Precision  = {metrics.box.mp * 100:.1f}%")
    print(f"  Recall     = {metrics.box.mr * 100:.1f}%")
    print(f"  mAP50      = {metrics.box.map50 * 100:.1f}%")
    print(f"  mAP50-95   = {metrics.box.map * 100:.1f}%")

    print(f"\nPER-CLASS ACCURACY BREAKDOWN:")
    print(f"  {'Class':<12} | {'Precision':>10} | {'Recall':>8} | {'mAP50':>8}")
    print("  " + "-" * 46)

    for i, class_name in enumerate(CLASS_NAMES):
        p_val   = metrics.box.p[i]    * 100 if i < len(metrics.box.p)    else 0.0
        r_val   = metrics.box.r[i]    * 100 if i < len(metrics.box.r)    else 0.0
        map_val = metrics.box.ap50[i] * 100 if i < len(metrics.box.ap50) else 0.0
        print(f"  {class_name:<12} | {p_val:>9.1f}% | {r_val:>7.1f}% | {map_val:>7.1f}%")

    print("=" * 65)


def run_single_image_test(model, image_path, confidence_threshold):
    if not os.path.exists(image_path):
        print(f"\nERROR: Image not found: {image_path}")
        return

    print(f"\nRunning detection on: {image_path}")
    print(f"Confidence threshold: {confidence_threshold * 100:.0f}%")
    print("-" * 65)

    results = model.predict(source=image_path, conf=confidence_threshold, verbose=False)[0]
    detected_boxes = results.boxes

    print(f"Total UI Components Detected: {len(detected_boxes)}\n")

    if len(detected_boxes) == 0:
        print("  No components detected at this confidence level.")
        print("  Tip: Try lowering threshold: --conf 0.10")
    else:
        print(f"  {'#':<3} | {'Component':<12} | {'Confidence':>11} | {'Bounding Box [x1, y1, x2, y2]'}")
        print("  " + "-" * 65)
        for i, box in enumerate(detected_boxes):
            class_id   = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            coords = [int(v) for v in box.xyxy[0].tolist()]
            print(f"  [{i+1:>2}] {class_name.upper():<12} | {confidence * 100:>10.1f}% | {coords}")

    output_dir = os.path.join(BASE_DIR, "data", "prepared", "verification_output")
    os.makedirs(output_dir, exist_ok=True)
    output_filename = f"detected_{os.path.basename(image_path)}"
    output_path = os.path.join(output_dir, output_filename)

    image_with_boxes = results.plot()
    Image.fromarray(image_with_boxes[..., ::-1]).save(output_path)

    print(f"\nVisual output saved to: {output_path}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Verify DrawX UI Detection Model")
    parser.add_argument("--image", default=None, help="Path to a sketch image")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold (default: 0.20)")
    parser.add_argument("--eval", action="store_true", help="Run full evaluation on test set")
    args = parser.parse_args()

    if not os.path.exists(MODEL_WEIGHTS):
        print(f"Model not found at: {MODEL_WEIGHTS}")
        print("Please train first: python step4_train_model.py")
        return

    from ultralytics import YOLO
    model = YOLO(MODEL_WEIGHTS)

    if args.eval:
        run_full_evaluation(model)
        return

    if args.image:
        run_single_image_test(model, args.image, args.conf)
        return

    test_folder = os.path.join(BASE_DIR, "data", "prepared", "yolo", "images", "test")
    test_images = sorted(
        glob.glob(os.path.join(test_folder, "*.png"))
        + glob.glob(os.path.join(test_folder, "*.jpg"))
    )
    if test_images:
        print(f"Testing on first test image: {test_images[0]}")
        run_single_image_test(model, test_images[0], args.conf)


if __name__ == "__main__":
    main()
