"""
Phase 1 - Sample Open Food Facts for products with usable ingredient imagery.

Strategy
--------
The Open Food Facts legacy search endpoint (search.pl) is cheap and reliable
for listing candidate product codes, but it does not tell us which uploaded
image (if any) is the "ingredients" photo. The per-product v2 API
(/api/v2/product/<code>.json) *does* expose a computed `image_ingredients_url`
field, so the pipeline is:

    1. search.pl  -> list of candidate product codes for a query/category
    2. v2 product API (per code) -> check image_ingredients_url is present
    3. download front + ingredients images for qualifying products
    4. write metadata.jsonl describing what was kept

This intentionally does NOT attempt to page through the full multi-million
product database. It samples a small, capped number of candidates per query
term, which is enough to reach the Phase 1 target of ~100-200 usable
products.
"""

import argparse
import json
import time
from pathlib import Path

import requests
from tqdm import tqdm

USER_AGENT = "ingredient-detection-research/0.1 (flamecyborg5@gmail.com)"
SEARCH_URL = "https://world.openfoodfacts.org/cgi/search.pl"
PRODUCT_URL = "https://world.openfoodfacts.org/api/v2/product/{code}.json"

# Broad, unrelated query terms so the sample spans different package types
# and design styles rather than one product category.
DEFAULT_QUERIES = [
    "chocolate", "cereal", "cookies", "chips", "yogurt",
    "pasta", "bread", "juice", "sauce", "soup",
]

PRODUCT_FIELDS = (
    "code,product_name,brands,lang,countries_tags,"
    "image_front_url,image_ingredients_url,ingredients_text"
)


def get_with_retry(url, params, max_retries=6, timeout=20):
    """Open Food Facts intermittently returns 503 under load; retry with backoff."""
    resp = None
    for attempt in range(max_retries):
        resp = requests.get(
            url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout
        )
        if resp.status_code == 200 and "json" in resp.headers.get("content-type", ""):
            return resp.json()
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(
        f"Request to {url} failed after {max_retries} retries "
        f"(last status={resp.status_code if resp is not None else 'n/a'})"
    )


def search_candidate_codes(query, page_size):
    data = get_with_retry(
        SEARCH_URL,
        {"search_terms": query, "json": 1, "page_size": page_size, "fields": "code"},
    )
    return [p["code"] for p in data.get("products", []) if p.get("code")]


def fetch_product(code):
    data = get_with_retry(
        PRODUCT_URL.format(code=code), {"fields": PRODUCT_FIELDS}
    )
    if data.get("status") != 1:
        return None
    return data.get("product")


def to_full_res(url):
    """The API's image_*_url fields point at a downscaled ".400.jpg" preview;
    the same path with ".full.jpg" serves the original upload."""
    for size in (".400.jpg", ".200.jpg", ".100.jpg"):
        if url.endswith(size):
            return url[: -len(size)] + ".full.jpg"
    return url


def download_image(url, dest_path, timeout=20):
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    dest_path.write_bytes(resp.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=150,
                         help="Number of qualifying products to collect")
    parser.add_argument("--per-query-candidates", type=int, default=60,
                         help="Candidate codes to pull per search query before filtering")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"),
                         help="Output directory for images + metadata")
    parser.add_argument("--sleep", type=float, default=0.3,
                         help="Seconds to sleep between per-product API calls (politeness)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.out_dir / "metadata.jsonl"

    seen_codes = set()
    kept = []

    with metadata_path.open("w") as meta_f:
        for query in DEFAULT_QUERIES:
            if len(kept) >= args.target:
                break

            print(f"[search] query={query!r}")
            try:
                codes = search_candidate_codes(query, args.per_query_candidates)
            except RuntimeError as e:
                print(f"  skipped query, search failed: {e}")
                continue

            for code in tqdm(codes, desc=f"  checking {query}"):
                if len(kept) >= args.target:
                    break
                if code in seen_codes:
                    continue
                seen_codes.add(code)

                try:
                    product = fetch_product(code)
                except RuntimeError as e:
                    print(f"  [warn] {code}: {e}")
                    continue
                time.sleep(args.sleep)

                if not product:
                    continue
                if not product.get("image_ingredients_url") or not product.get("image_front_url"):
                    continue

                product_dir = args.out_dir / code
                product_dir.mkdir(exist_ok=True)
                front_full_url = to_full_res(product["image_front_url"])
                ingredients_full_url = to_full_res(product["image_ingredients_url"])
                try:
                    download_image(front_full_url, product_dir / "front.jpg")
                    download_image(ingredients_full_url, product_dir / "ingredients.jpg")
                except requests.RequestException as e:
                    print(f"  [warn] {code}: image download failed: {e}")
                    continue

                record = {
                    "code": code,
                    "product_name": product.get("product_name"),
                    "brands": product.get("brands"),
                    "lang": product.get("lang"),
                    "countries_tags": product.get("countries_tags"),
                    "ingredients_text": product.get("ingredients_text"),
                    "image_front_url": front_full_url,
                    "image_ingredients_url": ingredients_full_url,
                    "front_path": str(product_dir / "front.jpg"),
                    "ingredients_path": str(product_dir / "ingredients.jpg"),
                }
                meta_f.write(json.dumps(record) + "\n")
                meta_f.flush()
                kept.append(record)

    print(f"\nDone. Collected {len(kept)} products with usable ingredient imagery.")
    print(f"Metadata written to {metadata_path}")


if __name__ == "__main__":
    main()
