"""
===========================================================================
 HELPER SCRIPT: DOWNLOAD & MERGE ROBOFLOW HAND-DRAWN WIREFRAME DATASETS
===========================================================================
 HOW TO USE:
  1. Go to Roboflow Universe:
     - WireframesMerged: https://universe.roboflow.com/codefree/wireframesmerged
     - Wireframe-to-Code: https://universe.roboflow.com/jakob-soens/wireframe-to-code
     - UI Sketch: https://universe.roboflow.com/ui-sketch/ui-sketch
  2. Click 'Export Dataset' -> Choose 'YOLOv8'.
  3. Copy your API Key or Download link.
  4. Run:
     python download_roboflow_dataset.py --api_key YOUR_API_KEY --project wireframesmerged
===========================================================================
"""

import os
import argparse
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROBOFLOW_TARGET_DIR = os.path.join(BASE_DIR, "data", "raw", "roboflow_wireframes")


def download_dataset(api_key, workspace, project, version=1):
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        import subprocess
        subprocess.check_call([os.sys.executable, "-m", "pip", "install", "roboflow"])
        from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    print(f"Downloading {workspace}/{project} version {version} in YOLOv8 format...")
    ds = proj.version(version).download("yolov8", location=ROBOFLOW_TARGET_DIR)
    print(f"Downloaded successfully to: {ROBOFLOW_TARGET_DIR}")
    return ds.location


def main():
    parser = argparse.ArgumentParser(description="Download Hand-Drawn Wireframes from Roboflow")
    parser.add_argument("--api_key", required=True, help="Your Roboflow API Key")
    parser.add_argument("--workspace", default="codefree", help="Roboflow workspace name")
    parser.add_argument("--project", default="wireframesmerged", help="Roboflow project name")
    parser.add_argument("--version", type=int, default=1, help="Dataset version number")
    args = parser.parse_args()

    download_dataset(args.api_key, args.workspace, args.project, args.version)


if __name__ == "__main__":
    main()
