"""One-off: re-download already-sampled images at full resolution instead of
the 400px preview, using URLs already saved in metadata.jsonl (no re-query
of the OFF API needed). Not part of the numbered pipeline; kept only as a
record of how the Phase 1 sample was corrected after inspection."""
import json
import time
from pathlib import Path

import requests

USER_AGENT = "ingredient-detection-research/0.1 (flamecyborg5@gmail.com)"


def to_full_res(url):
    for size in (".400.jpg", ".200.jpg", ".100.jpg"):
        if url.endswith(size):
            return url[: -len(size)] + ".full.jpg"
    return url


meta_path = Path("data/raw/metadata.jsonl")
records = [json.loads(l) for l in meta_path.open()]

updated = []
for rec in records:
    front_full = to_full_res(rec["image_front_url"])
    ing_full = to_full_res(rec["image_ingredients_url"])
    for url, path in ((front_full, rec["front_path"]), (ing_full, rec["ingredients_path"])):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
            r.raise_for_status()
            Path(path).write_bytes(r.content)
        except requests.RequestException as e:
            print(f"[warn] {rec['code']}: {e}")
    rec["image_front_url"] = front_full
    rec["image_ingredients_url"] = ing_full
    updated.append(rec)
    time.sleep(0.1)

with meta_path.open("w") as f:
    for rec in updated:
        f.write(json.dumps(rec) + "\n")

print(f"Upgraded {len(updated)} products to full-res images.")
