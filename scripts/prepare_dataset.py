"""
Filter the raw Open Food Facts sample down to images worth sending to
annotation.

Phase 2 inspection (contact sheets in data/sampled/) found that a
significant fraction of OFF "ingredients" images are already cropped by the
contributor down to a bare text strip with no surrounding packaging
context (e.g. a 3678x86px sliver of just ingredient text). Those give the
annotator nothing to draw a meaningful box around and would just produce a
box spanning ~100% of the image - not a useful localization example. This
script excludes them using an aspect-ratio heuristic and copies the rest
into data/sampled/for_annotation/ as flat, Roboflow-upload-ready images.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from PIL import Image


def is_pre_cropped_strip(image_path, max_aspect_ratio=4.0, max_retries=4):
    """Retries the read: on this machine, data/raw/ sits under iCloud Desktop
    sync with disk nearly full, so macOS's "Optimize Mac Storage" can evict a
    just-downloaded file's local content moments after it's written, making
    it transiently unreadable until re-materialized on the next access."""
    last_error = None
    for attempt in range(max_retries):
        try:
            with Image.open(image_path) as im:
                w, h = im.size
            ratio = max(w / h, h / w)
            return ratio > max_aspect_ratio
        except Exception as e:
            last_error = e
            image_path.read_bytes()  # force re-materialization from iCloud
            time.sleep(1.5 * (attempt + 1))
    raise last_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sampled/for_annotation"))
    parser.add_argument("--max-aspect-ratio", type=float, default=4.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(l) for l in args.metadata.open()]

    kept, excluded = [], []
    for rec in records:
        path = Path(rec["ingredients_path"])
        if not path.exists():
            excluded.append((rec["code"], "missing file"))
            continue
        try:
            if is_pre_cropped_strip(path, args.max_aspect_ratio):
                excluded.append((rec["code"], "pre-cropped text strip (extreme aspect ratio)"))
                continue
        except Exception as e:
            excluded.append((rec["code"], f"unreadable: {e}"))
            continue

        dest = args.out_dir / f"{rec['code']}_ingredients.jpg"
        shutil.copy(path, dest)
        kept.append(rec["code"])

    print(f"Kept {len(kept)} / {len(records)} images for annotation -> {args.out_dir}")
    print(f"Excluded {len(excluded)}:")
    for code, reason in excluded:
        print(f"  {code}: {reason}")


if __name__ == "__main__":
    main()
