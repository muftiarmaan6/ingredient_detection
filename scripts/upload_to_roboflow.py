"""
Upload the filtered Phase 2 image set (data/sampled/for_annotation/) to the
Roboflow project so a human annotator can draw ingredients_section boxes
in Roboflow Annotate.

This only uploads raw images - it does not create annotations. Annotation
(Phase 4) is done by a human in the Roboflow UI. Once done there, export the
project in YOLOv11 format into data/annotated/ and run verify_dataset.py.
"""

import argparse
import os
from pathlib import Path

from roboflow import Roboflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    parser.add_argument("--workspace", default="mufti-armaan")
    parser.add_argument("--project", default="ingredients-section-detection")
    parser.add_argument("--images-dir", type=Path, default=Path("data/sampled/for_annotation"))
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("Provide --api-key or set ROBOFLOW_API_KEY")

    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(args.workspace).project(args.project)

    images = sorted(args.images_dir.glob("*.jpg"))
    print(f"Uploading {len(images)} images to {args.workspace}/{args.project} ...")

    uploaded, failed = 0, []
    for img_path in images:
        try:
            project.upload(str(img_path), batch_name="phase1-off-sample")
            uploaded += 1
            if uploaded % 10 == 0:
                print(f"  {uploaded}/{len(images)}")
        except Exception as e:
            failed.append((img_path.name, str(e)))

    print(f"\nUploaded {uploaded}/{len(images)}")
    if failed:
        print(f"Failed {len(failed)}:")
        for name, err in failed:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
