"""
Phase 5 - Verify a YOLO-format annotated dataset before training.

Checks (per CLAUDE.md Phase 5):
  - every image has a corresponding label file (and vice versa)
  - no broken image paths / unreadable images
  - label lines are well-formed (5 fields) and class id is valid (== 0)
  - YOLO coordinates are valid (0-1 range, box fits inside image bounds)
  - reports basic stats to support the annotation-size / dataset-quality
    review called for before training

Does NOT check "does the box actually surround the ingredient section" —
that requires human visual review. Use `--visualize` to sample images with
boxes overlaid for that manual check.
"""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

VALID_CLASS_IDS = {0}


def find_pairs(images_dir, labels_dir):
    image_paths = sorted(
        p for p in images_dir.glob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    pairs = []
    issues = []
    label_stems = {p.stem for p in labels_dir.glob("*.txt")} if labels_dir.exists() else set()
    image_stems = {p.stem for p in image_paths}

    for img_path in image_paths:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            issues.append(f"[missing label] {img_path.name} has no matching .txt label")
            continue
        pairs.append((img_path, label_path))

    orphan_labels = label_stems - image_stems
    for stem in orphan_labels:
        issues.append(f"[orphan label] {stem}.txt has no matching image")

    return pairs, issues


def validate_pair(img_path, label_path):
    issues = []
    try:
        with Image.open(img_path) as im:
            width, height = im.size
    except Exception as e:
        return [f"[unreadable image] {img_path}: {e}"], []

    boxes = []
    lines = label_path.read_text().strip().splitlines()
    if not lines:
        issues.append(f"[empty label] {label_path} has no annotation lines")
        return issues, boxes

    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 5:
            issues.append(f"[bad format] {label_path}:{i+1} expected 5 fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            issues.append(f"[bad format] {label_path}:{i+1} non-numeric field")
            continue

        if cls_id not in VALID_CLASS_IDS:
            issues.append(f"[bad class] {label_path}:{i+1} class id {cls_id} not in {VALID_CLASS_IDS}")

        for name, val in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
            if not (0.0 <= val <= 1.0):
                issues.append(f"[out of range] {label_path}:{i+1} {name}={val} not in [0,1]")

        x_min, x_max = cx - w / 2, cx + w / 2
        y_min, y_max = cy - h / 2, cy + h / 2
        if x_min < -1e-6 or y_min < -1e-6 or x_max > 1 + 1e-6 or y_max > 1 + 1e-6:
            issues.append(f"[out of bounds] {label_path}:{i+1} box extends outside image")

        boxes.append((cls_id, cx, cy, w, h))

    if len(lines) > 1:
        issues.append(f"[multi-box] {label_path} has {len(lines)} boxes; policy expects exactly 1")

    return issues, boxes


def visualize_samples(pairs, out_dir, n=12, seed=0):
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = random.Random(seed).sample(pairs, min(n, len(pairs)))
    for img_path, label_path in sample:
        with Image.open(img_path).convert("RGB") as im:
            draw = ImageDraw.Draw(im)
            width, height = im.size
            for line in label_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                _, cx, cy, w, h = (float(x) for x in parts)
                cx, w = cx * width, w * width
                cy, h = cy * height, h * height
                draw.rectangle(
                    [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                    outline="red", width=4,
                )
            im.save(out_dir / img_path.name)
    print(f"Wrote {len(sample)} visualization(s) to {out_dir}")


def verify_split(split_dir, split_name):
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    if not images_dir.exists():
        print(f"[{split_name}] no images/ directory found, skipping")
        return [], []

    pairs, issues = find_pairs(images_dir, labels_dir)
    all_boxes = []
    for img_path, label_path in pairs:
        pair_issues, boxes = validate_pair(img_path, label_path)
        issues.extend(pair_issues)
        all_boxes.extend(boxes)

    print(f"[{split_name}] {len(pairs)} image/label pairs, {len(issues)} issue(s), {len(all_boxes)} box(es)")
    return pairs, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/annotated"))
    parser.add_argument("--visualize", action="store_true",
                         help="Save sample images with boxes drawn for manual review")
    parser.add_argument("--n-visualize", type=int, default=12)
    parser.add_argument("--out-viz-dir", type=Path, default=Path("data/annotated/_verify_viz"))
    args = parser.parse_args()

    total_issues = 0
    all_pairs = []
    for split in ("train", "valid", "test"):
        pairs, issues = verify_split(args.dataset_dir / split, split)
        all_pairs.extend(pairs)
        for issue in issues:
            print(" ", issue)
        total_issues += len(issues)

    data_yaml = args.dataset_dir / "data.yaml"
    if not data_yaml.exists():
        print(f"[data.yaml] MISSING at {data_yaml}")
        total_issues += 1
    else:
        print(f"[data.yaml] found at {data_yaml}")

    print(f"\nTotal issues: {total_issues}")
    print("PASS" if total_issues == 0 and all_pairs else "FAIL — do not train yet")

    if args.visualize and all_pairs:
        visualize_samples(all_pairs, args.out_viz_dir, n=args.n_visualize)


if __name__ == "__main__":
    main()
