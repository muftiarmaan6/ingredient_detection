"""
Part 2 entry point: given a product photo, reuse the existing YOLO detector
to find the nutrition_table region, crop it, send the crop to a Groq vision
model, and return structured nutrition JSON.

This module does not detect anything itself and does not retrain or modify
the YOLO model - see src/detection/detect.py for that. It also does not
compute any kind of health score - see the project's Part 3 for that. Its
only job is: crop in, structured JSON out.

Requires GROQ_API_KEY (put it in a local .env file - never commit it).
Optional GROQ_MODEL overrides the default vision model.

Batch mode (default): everything in input/ that has a nutrition_table
detection gets one JSON file in output/nutrition/, plus its crop saved to
output/crops/ for debugging.

    python -m src.extraction.groq_extractor

Single-image mode:

    python -m src.extraction.groq_extractor path/to/product_photo.jpg
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detection.detect import DEFAULT_MODEL as DEFAULT_YOLO_MODEL
from src.detection.detect import INPUT_DIR, IMAGE_EXTENSIONS, DEFAULT_CONF, find_detections
from src.extraction.schema import validate_and_normalize, empty_extraction

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")
FALLBACK_GROQ_MODEL = os.environ.get("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b")
CROPS_DIR = Path("output/crops")
NUTRITION_DIR = Path("output/nutrition")

SYSTEM_PROMPT = """You are a careful nutrition-label transcriber. You are shown a cropped \
photo of a nutrition facts table from packaged food. Your only job is to transcribe what is \
visibly printed - you are not a nutritionist and you must not estimate, calculate, or infer \
any value that is not legible in the image.

Rules you must follow exactly:
1. Only report values you can actually read in the image. Never guess a value that is blurry,
   cut off, or absent.
2. Preserve the exact units printed (g, mg, kcal, kJ, etc.) - map them onto the matching schema
   field, do not silently convert between units. This especially applies to energy: if the label's
   energy row is headed "Energy (kJ)" or shows a kJ value, that number belongs in energy_kj, NOT
   energy_kcal - even if only one energy unit is shown. Only fill energy_kcal when the label
   itself prints a kcal (or Calories) value, and only fill energy_kj when the label itself prints
   a kJ value. If the label shows both, fill both with their own printed numbers - never compute
   one from the other.
3. If the label shows both "per serving" and "per 100 g" (or "per 100 ml") values, extract BOTH
   into their own separate blocks. Do not merge or overwrite one with the other.
4. If a value is written as a bound rather than a number, such as "<1 g" or "<0.5g", preserve it
   as the string exactly as printed (e.g. "<1"), in that field. Do NOT round or convert it to 0.
5. A value that is explicitly printed as "0" (e.g. "0g") should be recorded as the number 0 -
   this is different from a value that is missing.
6. If a field is not present on the label at all, or is present but unreadable, set it to null.
   Do not invent a plausible-sounding number.
7. Respond with ONLY a single JSON object matching the schema you are given - no prose, no
   markdown code fences, no explanation.
8. Many labels state the serving size in a non-metric unit but also print a metric gram or mL
   equivalent in parentheses, e.g. "1 oz. (28g)", "1 1/4 cup (30g)", or "1 Tbsp (15 mL)" for a
   liquid. When that parenthetical metric equivalent is printed, put its number in serving_size_g
   (for a weight in grams) or serving_size_ml (for a volume in mL) - whichever the label actually
   shows, never both. This is separate from serving_size/serving_size_unit, which should still
   capture the label's primary stated unit (e.g. serving_size: "1", serving_size_unit: "oz.").
   If no metric equivalent is printed anywhere on the label, leave both null - do not estimate
   or convert one yourself.
9. In addition to transcribing the label, give a brief dietary suitability judgment based ONLY
   on the nutrient values you just transcribed (not on the brand, product name, or anything not
   derivable from the numbers). Populate "suitability":
   - generally_suitable_for: a short list of groups this nutrient profile is broadly fine for
     (e.g. "adults", "active individuals") - keep this list short and only include groups you
     have an actual nutrient-based reason to include.
   - caution_or_avoid_for: a list of {"group": ..., "reason": ...} objects for groups who should
     be cautious about or avoid this product BECAUSE OF a specific value you transcribed - e.g.
     {"group": "diabetics", "reason": "high sugar content (56g per 100g)"} or {"group":
     "hypertension/kidney patients", "reason": "high sodium (900mg per 100g)"}. Only include a
     group when a transcribed value actually supports it - do not pad the list with generic
     entries. Consider age groups (e.g. young children, elderly), and specific conditions
     (diabetes, hypertension, kidney disease, lactose intolerance if dairy is evident, etc.)
     where a transcribed value gives real grounds for concern. If nothing in the transcribed
     values gives grounds for caution, leave this list empty rather than inventing a reason.
   - Do NOT set a "disclaimer" field yourself - it is added automatically afterward.
   If no nutrient values could be transcribed at all, leave both suitability lists empty.

Output schema (respond with exactly this shape, filling in what you can read):
{
  "nutrition_basis": "per_serving" | "per_100g" | "per_100ml" | "both" | "unknown",
  "serving_size": <number or string or null>,
  "serving_size_unit": <string or null>,
  "serving_size_g": <number or null>,
  "serving_size_ml": <number or null>,
  "per_serving": { <nutrient fields, see below> } or null,
  "per_100g": { <nutrient fields, see below> } or null,
  "per_100ml": { <nutrient fields, see below> } or null,
  "suitability": {
    "generally_suitable_for": [<string>, ...],
    "caution_or_avoid_for": [{"group": <string>, "reason": <string>}, ...]
  }
}

Each present block (per_serving / per_100g / per_100ml) should contain exactly these fields,
each a number, a bound string like "<1", or null:
  energy_kcal, energy_kj, total_fat_g, saturated_fat_g, trans_fat_g, cholesterol_mg, sodium_mg,
  total_carbohydrate_g, dietary_fiber_g, total_sugars_g, added_sugars_g, protein_g

Set a block to null entirely if that basis isn't shown on the label at all. Set
nutrition_basis to "both" only if you filled in more than one of the three blocks."""

USER_PROMPT = "Transcribe this nutrition facts table into the JSON schema you were given."


def crop_nutrition_table(yolo_model, image_path, crops_dir=CROPS_DIR, conf=DEFAULT_CONF):
    """
    Run YOLO detection (reusing src.detection.detect's inference path) and,
    if a nutrition_table was found, crop and save that region.

    Returns (crop_path, confidence, box_xyxy) or (None, None, None) if
    nothing was detected above the confidence threshold.
    """
    image_path = Path(image_path)
    detections = find_detections(yolo_model, image_path, conf=conf, best_only=True)
    if not detections:
        return None, None, None

    confidence, box = detections[0]
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"invalid bounding box from detector: {box}")

    im = Image.open(image_path).convert("RGB")
    crop = im.crop((x0, y0, x1, y1))

    crops_dir = Path(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crops_dir / f"{image_path.stem}.jpg"
    crop.save(crop_path)

    return crop_path, confidence, box


def image_to_data_url(image_path):
    image_bytes = Path(image_path).read_bytes()
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def call_groq_vision(client, model, crop_path):
    """
    Send the crop to Groq and return the raw text response.

    reasoning_effort="none" turns off this model's "thinking" mode - left on
    its default, it spends its output-token budget on chain-of-thought
    before ever emitting the JSON, which for a transcription task this
    simple just burns tokens and risks truncating before valid JSON is
    produced (this is not hypothetical - it's what happened in testing).
    max_completion_tokens is set generously as a second safety net.
    """
    data_url = image_to_data_url(crop_path)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
        reasoning_effort="none",
        max_completion_tokens=3072,
    )
    return response.choices[0].message.content


def parse_json_response(raw_text):
    """
    Parse Groq's response text as JSON. Tolerates a response wrapped in a
    markdown code fence even though the prompt asks it not to.
    Returns (data_dict_or_None, error_str_or_None).
    """
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON in Groq response: {e}"


def extract_nutrition(client, yolo_model, image_path, groq_model=DEFAULT_GROQ_MODEL,
                       crops_dir=CROPS_DIR, conf=DEFAULT_CONF, fallback_model=FALLBACK_GROQ_MODEL):
    """
    Full Part 2 pipeline for one image: detect -> crop -> Groq -> structured
    JSON. Never raises for expected failure modes (no detection, API error,
    bad JSON) - those are reported in the returned result dict instead, per
    the project's error-handling requirements.

    If groq_model hits a rate limit specifically (not any other error - a
    bad request or an auth failure would fail the same way on any model, so
    retrying with a different one wouldn't help and would just mask the
    real problem), automatically retries once with fallback_model, which
    has its own separate daily quota on Groq. result["model"] and
    result["fallback_used"] reflect whichever model actually produced the
    response, so it's always clear from the saved JSON which one was used.
    """
    import groq

    image_path = Path(image_path)
    result = {
        "success": False,
        "confidence": None,
        "box": None,
        "crop_path": None,
        "model": groq_model,
        "fallback_used": False,
        "both_groq_models_failed": False,
        "data": None,
        "raw_response": None,
        "issues": [],
        "error": None,
    }

    try:
        crop_path, confidence, box = crop_nutrition_table(yolo_model, image_path, crops_dir, conf)
    except Exception as e:
        result["error"] = f"detection/crop failed: {e}"
        return result

    if crop_path is None:
        result["error"] = "no nutrition table detected"
        return result

    result["confidence"] = confidence
    result["box"] = box
    result["crop_path"] = str(crop_path)

    try:
        raw_text = call_groq_vision(client, groq_model, crop_path)
    except groq.RateLimitError as e:
        if fallback_model and fallback_model != groq_model:
            try:
                raw_text = call_groq_vision(client, fallback_model, crop_path)
                result["model"] = fallback_model
                result["fallback_used"] = True
            except Exception as e2:
                result["error"] = (
                    f"Groq API call failed on primary model {groq_model} (rate limited: {e}), "
                    f"and fallback model {fallback_model} also failed: {e2}"
                )
                result["both_groq_models_failed"] = True
                return result
        else:
            result["error"] = f"Groq API call failed (rate limited): {e}"
            result["both_groq_models_failed"] = True
            return result
    except Exception as e:
        result["error"] = f"Groq API call failed: {e}"
        return result

    result["raw_response"] = raw_text

    data, parse_error = parse_json_response(raw_text)
    if parse_error:
        result["error"] = parse_error
        return result

    normalized, issues = validate_and_normalize(data)
    result["data"] = normalized
    result["issues"] = issues
    result["success"] = True
    return result


def get_groq_client():
    """
    Build a Groq client, failing clearly (not silently) if the API key is
    missing or the groq package isn't installed.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY is not set. Put it in a local .env file (see .env.example).",
              file=sys.stderr)
        sys.exit(1)

    try:
        from groq import Groq
    except ImportError:
        print("Error: the 'groq' package is not installed. Run: pip install groq", file=sys.stderr)
        sys.exit(1)

    return Groq(api_key=api_key)


def run_batch(in_dir=INPUT_DIR, nutrition_dir=NUTRITION_DIR, crops_dir=CROPS_DIR,
              yolo_model_path=DEFAULT_YOLO_MODEL, groq_model=DEFAULT_GROQ_MODEL, conf=DEFAULT_CONF):
    from ultralytics import YOLO

    in_dir, nutrition_dir = Path(in_dir), Path(nutrition_dir)
    images = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    already_done = {p.stem for p in nutrition_dir.glob("*.json")} if nutrition_dir.exists() else set()
    todo = [p for p in images if p.stem not in already_done]

    if not images:
        print(f"No images found in {in_dir}/")
        return
    if not todo:
        print(f"All {len(images)} image(s) in {in_dir}/ already have output in {nutrition_dir}/")
        return

    client = get_groq_client()
    yolo_model = YOLO(yolo_model_path)
    nutrition_dir.mkdir(parents=True, exist_ok=True)

    for image_path in todo:
        result = extract_nutrition(client, yolo_model, image_path, groq_model, crops_dir, conf)
        out_path = nutrition_dir / f"{image_path.stem}.json"
        out_path.write_text(json.dumps(result, indent=2))
        if result["success"]:
            print(f"{image_path.name} -> {out_path} (confidence={result['confidence']:.3f})")
        else:
            print(f"{image_path.name}: {result['error']} -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, nargs="?", default=None,
                         help="Path to a single product photo. Omit to batch-process everything in input/.")
    parser.add_argument("--yolo-model", default=DEFAULT_YOLO_MODEL, help="Path to trained YOLO weights")
    parser.add_argument("--groq-model", default=DEFAULT_GROQ_MODEL, help="Groq vision model id")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Minimum detection confidence")
    parser.add_argument("--crops-dir", default=CROPS_DIR, type=Path, help="Where to save nutrition-table crops")
    parser.add_argument("--out-dir", default=NUTRITION_DIR, type=Path, help="Where to save extraction JSON (batch mode)")
    args = parser.parse_args()

    if args.image is None:
        run_batch(INPUT_DIR, args.out_dir, args.crops_dir, args.yolo_model, args.groq_model, args.conf)
        return

    from ultralytics import YOLO

    yolo_model = YOLO(args.yolo_model)
    detections = find_detections(yolo_model, args.image, conf=args.conf, best_only=True)
    if not detections:
        print("No nutrition table detected.")
        return

    confidence, _ = detections[0]
    print("Nutrition table detected")
    print(f"Confidence: {confidence:.2f}")
    print()

    client = get_groq_client()
    result = extract_nutrition(client, yolo_model, args.image, args.groq_model, args.crops_dir, args.conf)

    if not result["success"]:
        print(f"Extraction failed: {result['error']}")
        if result["raw_response"]:
            print(f"Raw response was: {result['raw_response']}")
        sys.exit(1)

    print("Extracted nutrition:\n")
    print(json.dumps(result["data"], indent=2))
    if result["issues"]:
        print("\nIssues:")
        for issue in result["issues"]:
            print(" -", issue)


if __name__ == "__main__":
    main()
