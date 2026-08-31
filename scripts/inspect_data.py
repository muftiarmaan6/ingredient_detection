"""
Phase 2 - Build a contact sheet for visually inspecting sampled images.

Reads data/raw/metadata.jsonl (written by download_data.py) and lays out
the front + ingredients image pairs into grid contact sheets so they can be
eyeballed for resolution, lighting, blur, text readability, orientation,
and general usefulness before any annotation work starts.
"""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_records(metadata_path):
    records = []
    with open(metadata_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def make_contact_sheet(records, out_path, thumb_size=200, cols=8, label=True):
    """One row per product: front thumbnail next to ingredients thumbnail."""
    n = len(records)
    if n == 0:
        print("No records to render.")
        return

    pair_w = thumb_size * 2 + 10
    row_h = thumb_size + (20 if label else 0)
    rows_per_sheet = 20
    cell_cols = 1  # one product pair per row, stacked, for readability

    sheets = math.ceil(n / rows_per_sheet)
    for sheet_idx in range(sheets):
        chunk = records[sheet_idx * rows_per_sheet:(sheet_idx + 1) * rows_per_sheet]
        sheet = Image.new("RGB", (pair_w, row_h * len(chunk)), "white")
        draw = ImageDraw.Draw(sheet)

        for i, rec in enumerate(chunk):
            y = i * row_h
            for j, key in enumerate(("front_path", "ingredients_path")):
                path = rec.get(key)
                x = j * (thumb_size + 10)
                try:
                    im = Image.open(path).convert("RGB")
                    im.thumbnail((thumb_size, thumb_size))
                    sheet.paste(im, (x, y))
                except Exception as e:
                    draw.rectangle([x, y, x + thumb_size, y + thumb_size], outline="red")
                    draw.text((x + 5, y + 5), f"ERR: {e}", fill="red")
            if label:
                caption = f"{rec.get('code')} | {rec.get('product_name')}"
                draw.text((0, y + thumb_size), caption[:80], fill="black")

        out_file = out_path / f"contact_sheet_{sheet_idx:02d}.jpg"
        sheet.save(out_file, quality=85)
        print(f"wrote {out_file} ({len(chunk)} products)")


def summarize(records):
    print(f"\nTotal products: {len(records)}")
    langs = {}
    for r in records:
        lang = r.get("lang") or "unknown"
        langs[lang] = langs.get(lang, 0) + 1
    print("Language distribution:", dict(sorted(langs.items(), key=lambda kv: -kv[1])))

    resolutions = []
    for r in records:
        try:
            with Image.open(r["ingredients_path"]) as im:
                resolutions.append(im.size)
        except Exception:
            pass
    if resolutions:
        widths = [w for w, h in resolutions]
        heights = [h for w, h in resolutions]
        print(f"Ingredients-image resolution: width min/avg/max = "
              f"{min(widths)}/{sum(widths)//len(widths)}/{max(widths)}, "
              f"height min/avg/max = {min(heights)}/{sum(heights)//len(heights)}/{max(heights)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sampled"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.metadata)
    summarize(records)
    make_contact_sheet(records, args.out_dir)


if __name__ == "__main__":
    main()
