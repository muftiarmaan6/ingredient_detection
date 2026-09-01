"""
Merge the Nutrition_table_detection.v14i.yolov12/ Roboflow export (which
ships an imbalanced 212/1008 train/valid split and no test set) into a
single pool and re-split 80/10/10 into data/final/nutrition_table_detection/.

Images are grouped by their pre-augmentation source name before splitting
(e.g. "image_402_jpg.rf.<hash>.jpg" -> group "image_402_jpg") so that
rotated/augmented copies of the same source photo always land in the same
split. Without this, near-duplicate augmented views of one photo could be
split across train and valid/test, inflating validation performance.
"""

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE_DIR = Path("Nutrition_table_detection.v14i.yolov12")
DEST_DIR = Path("data/final/nutrition_table_detection")
SPLITS = ("train", "valid", "test")
RATIOS = {"train": 0.8, "valid": 0.1, "test": 0.1}

GROUP_RE = re.compile(r"\.rf\.[a-f0-9]+(\.[A-Za-z0-9]+)$")


def group_key(filename: str) -> str:
    return GROUP_RE.sub(r"\1", filename).rsplit(".", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = []  # (image_path, label_path)
    for split in ("train", "valid"):
        img_dir = SOURCE_DIR / split / "images"
        lbl_dir = SOURCE_DIR / split / "labels"
        for img_path in sorted(img_dir.iterdir()):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                print(f"skipping {img_path.name}: no label file")
                continue
            pairs.append((img_path, lbl_path))

    groups = defaultdict(list)
    for img_path, lbl_path in pairs:
        groups[group_key(img_path.name)].append((img_path, lbl_path))

    group_keys = list(groups.keys())
    random.Random(args.seed).shuffle(group_keys)

    n = len(group_keys)
    n_train = int(n * RATIOS["train"])
    n_valid = int(n * RATIOS["valid"])
    split_keys = {
        "train": group_keys[:n_train],
        "valid": group_keys[n_train:n_train + n_valid],
        "test": group_keys[n_train + n_valid:],
    }

    for split in SPLITS:
        (DEST_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (DEST_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = {}
    for split in SPLITS:
        n_files = 0
        for key in split_keys[split]:
            for img_path, lbl_path in groups[key]:
                shutil.copy(img_path, DEST_DIR / split / "images" / img_path.name)
                shutil.copy(lbl_path, DEST_DIR / split / "labels" / lbl_path.name)
                n_files += 1
        counts[split] = (len(split_keys[split]), n_files)

    data_yaml = DEST_DIR / "data.yaml"
    data_yaml.write_text(
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "\n"
        "nc: 1\n"
        "names: ['nutrition_table']\n"
    )

    print(f"Source groups (unique source photos): {n}")
    for split in SPLITS:
        n_groups, n_files = counts[split]
        print(f"  {split}: {n_groups} source photos -> {n_files} files")
    print(f"Wrote dataset to {DEST_DIR} with {data_yaml}")


if __name__ == "__main__":
    main()
