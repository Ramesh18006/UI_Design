"""
===========================================================================
 STEP 4: TRAIN DRAWX UI DETECTION MODEL (With Phone Camera Augmentations)
===========================================================================
 Trains YOLOv8 Nano with realistic data augmentations to bridge the gap
 between clean digital sketches and rough phone photos of paper sketches:
  - Perspective & Shear: Simulates holding the phone at tilted angles
  - Rotation (degrees=12): Simulates skewed paper orientation
  - HSV Hue & Saturation: Simulates blue ballpoint pen, black gel pen, pencil
  - HSV Value: Simulates shadows and uneven room lighting on paper
  - Mosaic disabled (mosaic=0.0): Preserves document UI structure
===========================================================================
"""

import os
import glob
import shutil
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAML_PATH = os.path.join(BASE_DIR, "data", "prepared", "yolo", "dataset.yaml")
WEIGHTS_PATH = os.path.join(BASE_DIR, "yolov8n.pt")
MODELS_DIR = os.path.join(BASE_DIR, "data", "prepared", "models")


def main():
    print("=" * 65)
    print(" STEP 4: TRAINING DRAWX UI DETECTION MODEL ")
    print("=" * 65)

    if not os.path.exists(YAML_PATH):
        print(f"\nERROR: dataset.yaml not found! Run step 3 first.")
        return

    from ultralytics import YOLO
    import torch

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Hardware: {'GPU (CUDA)' if device == '0' else 'CPU'}")

    weights_to_load = WEIGHTS_PATH if os.path.exists(WEIGHTS_PATH) else "yolov8n.pt"
    print(f"Base weights: {weights_to_load}")

    model = YOLO(weights_to_load)
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Clear old weights from any previous 5-class run so only fresh 6-class weights exist
    run_dir = os.path.join(MODELS_DIR, "drawx_detector")
    weights_dir = os.path.join(run_dir, "weights")
    if os.path.exists(weights_dir):
        for wf in glob.glob(os.path.join(weights_dir, "*.pt")):
            os.remove(wf)

    print("\n" + "=" * 65)
    print(" ROBUST PHONE CAMERA & PAPER AUGMENTATIONS ENABLED ")
    print("=" * 65)
    print("  classes     = 6 (button, heading, text, image, input, card)")
    print("  epochs      = 50 (with cosine LR + early stopping patience=15)")
    print("  imgsz       = 640")
    print("  batch       = 8")
    print("  degrees     = 10.0  (Tilted paper angles)")
    print("  shear       = 4.0   (Phone camera angle distortion)")
    print("  perspective = 0.0005(3D perspective warp)")
    print("  hsv_h       = 0.15  (Pen ink color variations)")
    print("  hsv_s       = 0.40  (Ink saturation)")
    print("  hsv_v       = 0.35  (Shadows & paper lighting gradients)")
    print("  rect        = True  (Preserves document aspect ratio)")
    print("  mosaic      = 0.0   (Preserves UI layout geometry)")
    print("=" * 65)
    print("\nStarting training...")

    results = model.train(
        data        = YAML_PATH,
        epochs      = 50,
        imgsz       = 640,
        batch       = 8,
        device      = device,
        project     = MODELS_DIR,
        name        = "drawx_detector",
        exist_ok    = True,
        patience    = 15,
        cos_lr      = True,
        cache       = False,
        rect        = True,
        mosaic      = 0.0,
        degrees     = 10.0,
        translate   = 0.1,
        scale       = 0.25,
        shear       = 4.0,
        perspective = 0.0005,
        hsv_h       = 0.15,
        hsv_s       = 0.40,
        hsv_v       = 0.35,
        fliplr      = 0.0,
        workers     = 0,
        save        = True,
        verbose     = True,
    )

    print("\n" + "=" * 65)
    print(" TRAINING COMPLETE! ")
    print("=" * 65)

    best_model_path = os.path.join(MODELS_DIR, "drawx_detector", "weights", "best.pt")
    if os.path.exists(best_model_path):
        size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
        print(f"Best model weights: {best_model_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
