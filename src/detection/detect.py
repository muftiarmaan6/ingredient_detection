"""
Entry point for the YOLO detection stage: given a product photo, locate the
nutrition_table region and draw a labeled bounding box around it.

This is deliberately scoped to just "find the box" - reading the region's
text (OCR) is out of scope for this project.

Batch mode (default): drop product photos into input/, run this script with
no arguments, and get one annotated image per input photo in output/ (same
photo, with the detected box and its confidence score drawn on it), named
after the source file.

    python -m src.detection.detect

Single-image mode: run detection on just one photo, anywhere on disk.

    python -m src.detection.detect path/to/product_photo.jpg

    python -m src.detection.detect path/to/product_photo.jpg \\
        --model runs/detect/nutrition_table_baseline/weights/best.pt \\
        --out-dir output \\
        --conf 0.5

    # to see every raw detection instead of just the best one:
    python -m src.detection.detect path/to/product_photo.jpg --all

Eval mode: run detection over an entire dataset split (e.g. the held-out
test set) and report the miss rate - how many images got no detection at
all, not just localization accuracy.

    python -m src.detection.detect --eval data/final/nutrition_table_detection/test/images
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

DEFAULT_MODEL = "runs/detect/nutrition_table_baseline/weights/best.pt"
DEFAULT_CONF = 0.5
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BOX_COLOR = (255, 0, 0)
BOX_WIDTH = 4


def find_detections(model, image_path, conf=DEFAULT_CONF, best_only=True):
    """
    Run an already-loaded YOLO model on a single image and return its raw
    detection(s) - no drawing, no saving. This is the single inference
    entry point other modules (e.g. src/extraction/) should reuse rather
    than re-implementing detection.

    Returns a list of (confidence, box_xyxy), highest confidence first.
    best_only=True (the default) keeps just the single highest-confidence
    detection, since a product photo has at most one nutrition table.
    """
    results = model.predict(source=str(image_path), conf=conf, device="cpu", verbose=False)
    boxes = list(results[0].boxes)
    if best_only and boxes:
        boxes = [max(boxes, key=lambda b: float(b.conf[0]))]
    return [(float(b.conf[0]), tuple(b.xyxy[0].tolist())) for b in boxes]


def detect_and_annotate(model, image_path, out_dir, conf=DEFAULT_CONF, best_only=True):
    """
    Run an already-loaded YOLO model on a single image, draw a labeled
    bounding box around each detected nutrition_table region, and save the
    full annotated image (not a crop).

    A product photo has at most one nutrition table, so by default only the
    single highest-confidence detection is drawn (best_only=True) - this
    filters out the kind of lower-confidence, overlapping/wrong boxes (e.g.
    the model latching onto the ingredients list, which is visually similar:
    a bordered box of dense text) that raising conf alone doesn't fully
    catch. Pass best_only=False to draw every detection above the confidence
    threshold instead.

    Returns (output_path, detections) where detections is a list of
    (confidence, box_xyxy). An empty detections list means the model found
    nothing it was confident about - per the project's annotation rule, that
    should be treated as "no nutrition section visible", not forced into a
    fake box. The image is still saved (unannotated) in that case.
    """
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detections = find_detections(model, image_path, conf, best_only)

    im = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    for confidence, (x0, y0, x1, y1) in detections:
        draw.rectangle((x0, y0, x1, y1), outline=BOX_COLOR, width=BOX_WIDTH)
        label = f"{confidence:.2f}"
        text_y = max(0, y0 - 18)
        draw.rectangle((x0, text_y, x0 + 10 * len(label) + 6, text_y + 16), fill=BOX_COLOR)
        draw.text((x0 + 3, text_y), label, fill=(255, 255, 255))

    out_path = out_dir / f"{image_path.stem}.jpg"
    im.save(out_path)
    return out_path, detections


def run_batch(model_path=DEFAULT_MODEL, in_dir=INPUT_DIR, out_dir=OUTPUT_DIR, conf=DEFAULT_CONF, best_only=True):
    """
    Process every image in in_dir that doesn't already have a matching
    output in out_dir, so re-running is safe and only new images do work.
    """
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    images = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    already_done = {p.stem for p in out_dir.glob("*.jpg")} if out_dir.exists() else set()
    todo = [p for p in images if p.stem not in already_done]

    if not images:
        print(f"No images found in {in_dir}/")
        return
    if not todo:
        print(f"All {len(images)} image(s) in {in_dir}/ already have output in {out_dir}/")
        return

    model = YOLO(model_path)
    for image_path in todo:
        out_path, detections = detect_and_annotate(model, image_path, out_dir, conf, best_only)
        if not detections:
            print(f"{image_path.name}: no nutrition_table detected (conf >= {conf}) -> {out_path}")
        else:
            for confidence, box in detections:
                print(f"{image_path.name} -> {out_path} (confidence={confidence:.3f})")


def run_eval(model_path=DEFAULT_MODEL, in_dir=None, out_dir=Path("output_test"), conf=DEFAULT_CONF):
    """
    Run detection over every image in in_dir and report the miss rate: the
    fraction of images with no detection at all (conf never crossed the
    threshold), as distinct from localization accuracy. Annotated images
    (or the plain original for misses) are saved to out_dir.
    """
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    images = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        print(f"No images found in {in_dir}/")
        return

    model = YOLO(model_path)
    hits, misses = [], []
    for image_path in images:
        _, detections = detect_and_annotate(model, image_path, out_dir, conf)
        if detections:
            hits.append((image_path.name, detections[0][0]))
        else:
            misses.append(image_path.name)

    n = len(images)
    print(f"Total images: {n}")
    print(f"Detected: {len(hits)} ({100 * len(hits) / n:.1f}%)")
    print(f"Missed:   {len(misses)} ({100 * len(misses) / n:.1f}%)")
    if hits:
        confs = [c for _, c in hits]
        print(f"Confidence on hits: min={min(confs):.3f} max={max(confs):.3f} avg={sum(confs) / len(confs):.3f}")
    if misses:
        print("\nMissed files:")
        for m in misses:
            print(" ", m)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, nargs="?", default=None,
                         help="Path to a single product photo. Omit to batch-process everything in input/.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to trained YOLO weights")
    parser.add_argument("--out-dir", default=None, help="Where to save the annotated image(s)")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Minimum detection confidence")
    parser.add_argument("--all", action="store_true", help="Draw every detection instead of just the best one")
    parser.add_argument("--eval", type=Path, default=None, metavar="IMAGE_DIR",
                         help="Run over every image in IMAGE_DIR and report the miss rate instead of normal batch mode")
    args = parser.parse_args()

    if args.eval is not None:
        run_eval(args.model, args.eval, args.out_dir or Path("output_test"), args.conf)
        return

    if args.image is None:
        run_batch(args.model, INPUT_DIR, args.out_dir or OUTPUT_DIR, args.conf, best_only=not args.all)
        return

    model = YOLO(args.model)
    out_path, detections = detect_and_annotate(model, args.image, args.out_dir or OUTPUT_DIR, args.conf, best_only=not args.all)

    if not detections:
        print(f"No nutrition_table detected in {args.image} (conf >= {args.conf}) -> {out_path}")
        return

    for confidence, box in detections:
        print(f"Saved {out_path} (confidence={confidence:.3f}, box={box})")


if __name__ == "__main__":
    main()
