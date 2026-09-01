"""
Part 3: deterministic Nutrition Index, computed from the structured JSON
Part 2 already produces. This module never calls an LLM - the whole point
of keeping it separate from src/extraction/ is that the score has to be
reproducible: the same input JSON always yields the same grade.

Algorithm: the original ("classic", pre-2023) Nutri-Score formula for
general solid foods, as documented by Open Food Facts / the French Public
Health Agency (Santé publique France). Sources consulted while
implementing this (checked live, not from memory, since getting the point
tables wrong would silently mis-grade every product):
  - https://world.openfoodfacts.org/nutriscore-formula
  - https://en.wikipedia.org/wiki/Nutri-Score

We deliberately do NOT implement the 2023 revision (it uses different,
category-specific tables - e.g. beverages get their own table entirely -
and the sources available while building this didn't have a complete,
verifiable point-by-point breakdown of it). We also do not implement the
"fruit/vegetables/nuts/legumes" positive-points component at all: that
requires knowing the % of the product's composition made of fruit, veg,
nuts, and legumes, which isn't derivable from a nutrition-facts table -
it requires the ingredients list, which this project's OCR stage was
explicitly scoped to not read (see CLAUDE.md / Part 2 spec). Its point
contribution is treated as 0 throughout, which is the same as saying "no
credit given for produce content, since we can't see the ingredients" -
not "this product contains no fruit/veg." This is documented here because
it measurably affects the protein-exclusion rule below.

Grades run A (best) through E (worst), same letters and cutoffs Nutri-Score
uses, but treat this as a nutrition-facts-only approximation of Nutri-Score
rather than an official Nutri-Score, given the omission above.
"""

import json
from pathlib import Path

# Each table is a list of (upper_bound_exclusive, points) pairs, checked in
# order - the first bound the value is strictly less than wins. The last
# entry's bound is None, meaning "everything above the previous bound."
ENERGY_KCAL_TABLE = [
    (80, 0), (160, 1), (240, 2), (320, 3), (400, 4),
    (480, 5), (560, 6), (640, 7), (720, 8), (800, 9), (None, 10),
]
SUGAR_G_TABLE = [
    (4.5, 0), (9.0, 1), (13.5, 2), (18.0, 3), (22.5, 4),
    (27.0, 5), (31.0, 6), (36.0, 7), (40.0, 8), (45.0, 9), (None, 10),
]
SAT_FAT_G_TABLE = [
    (1.5, 0), (3.0, 1), (4.5, 2), (6.0, 3), (7.5, 4),
    (9.0, 5), (10.5, 6), (12.0, 7), (13.5, 8), (None, 9),
]
SODIUM_MG_TABLE = [
    (90, 0), (180, 1), (270, 2), (360, 3), (450, 4),
    (540, 5), (630, 6), (720, 7), (810, 8), (900, 9), (None, 10),
]
FIBER_G_TABLE = [
    (0.7, 0), (1.4, 1), (2.1, 2), (2.8, 3), (3.5, 4), (None, 5),
]
PROTEIN_G_TABLE = [
    (1.6, 0), (3.2, 1), (4.8, 2), (6.4, 3), (8.0, 4), (None, 5),
]

GRADE_CUTOFFS = [(-1, "A"), (2, "B"), (10, "C"), (18, "D"), (None, "E")]

NEGATIVE_FIELDS = ["energy_kcal", "saturated_fat_g", "total_sugars_g", "sodium_mg"]
POSITIVE_FIELDS = ["dietary_fiber_g", "protein_g"]
REQUIRED_FIELDS = NEGATIVE_FIELDS + POSITIVE_FIELDS


def _points_for(value, table):
    for bound, points in table:
        if bound is None or value < bound:
            return points
    return table[-1][1]


def _grade_for(score):
    for bound, grade in GRADE_CUTOFFS:
        if bound is None or score <= bound:
            return grade
    return GRADE_CUTOFFS[-1][1]


def to_number(value):
    """
    Coerce one extracted nutrient value to a float for scoring, or None if
    it can't be. Handles the value types Part 2's schema actually produces:
    a plain number, a bound string like "<1" (the printed number is used -
    e.g. "<1" -> 1.0 - noted by the caller as an approximation, never
    silently treated as exact), or null/unparseable text -> None.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lstrip("<>~").strip()
        try:
            return float(text)
        except ValueError:
            return None
    return None


# A single packaged-food serving is essentially never outside this range in
# practice (a stick of gum is a few grams; a large ready-meal serving tops
# out well under this). Values outside it are far more likely to be a
# misread of the label (digits merged from an adjacent number, a different
# line altogether) than a real, unusually large or small serving - vision
# models have been observed to occasionally hallucinate such values on
# cluttered or multi-column labels (see e.g. a Cheerios label with two
# overlapping age-group serving lines producing 30g on one extraction call
# and an implausible 230g on another, for the exact same photo). Rather
# than trust an implausible number and silently produce a wildly wrong
# grade, such values are rejected here and treated as unreadable.
MIN_PLAUSIBLE_SERVING_G = 1
MAX_PLAUSIBLE_SERVING_G = 500
MIN_PLAUSIBLE_SERVING_ML = 1
MAX_PLAUSIBLE_SERVING_ML = 1000


def normalize_to_per_100(extraction):
    """
    Produce a per-100g nutrient dict (values already coerced to float or
    None) from an extraction result, per the project's decision to always
    score on a per-100g basis:

      - per_100g present -> used directly.
      - per_100ml present (and per_100g absent) -> used directly as if it
        were per_100g. This is a simplification: Nutri-Score officially
        scores beverages against a separate table with different
        thresholds, which isn't implemented here (see module docstring) -
        callers should treat scores for liquids as approximate.
      - only per_serving present -> converted using serving_size_g (for
        solids) or serving_size_ml (for liquids, treated as grams via a
        1 mL = 1 g density approximation - reasonable for foods/beverages,
        which are overwhelmingly close to water density, but noted here
        because it IS an approximation). Returns None (not a best-effort
        guess at the serving weight itself) if neither was captured, since
        guessing a serving weight would silently fabricate the basis for
        every downstream number. A serving_size_g/ml outside a plausible
        range (see MIN/MAX_PLAUSIBLE_SERVING_* above) is treated the same
        as missing, not trusted as-is.

    Returns (per_100_dict_or_None, basis_used, approximated_fields,
    rejected_values) where approximated_fields lists which of the returned
    values came from a bound string like "<1" rather than an exact printed
    number, and rejected_values lists any serving-size value that was
    thrown out for being implausible.
    """
    approximated = []
    rejected = []

    def build(block):
        out = {}
        for field in REQUIRED_FIELDS:
            raw = block.get(field)
            num = to_number(raw)
            if num is not None and isinstance(raw, str):
                approximated.append(field)
            out[field] = num
        return out

    if extraction.get("per_100g"):
        return build(extraction["per_100g"]), "per_100g", approximated, rejected

    if extraction.get("per_100ml"):
        return (build(extraction["per_100ml"]), "per_100ml (treated as per_100g - see caveats)",
                approximated, rejected)

    per_serving = extraction.get("per_serving")
    if per_serving:
        serving_size_g = to_number(extraction.get("serving_size_g"))
        if serving_size_g is not None:
            if MIN_PLAUSIBLE_SERVING_G <= serving_size_g <= MAX_PLAUSIBLE_SERVING_G:
                scaled = build(per_serving)
                factor = 100.0 / serving_size_g
                scaled = {k: (v * factor if v is not None else None) for k, v in scaled.items()}
                return (scaled, f"per_serving scaled to per_100g (serving_size_g={serving_size_g})",
                        approximated, rejected)
            rejected.append(f"serving_size_g={serving_size_g} outside plausible range "
                             f"[{MIN_PLAUSIBLE_SERVING_G}, {MAX_PLAUSIBLE_SERVING_G}], ignored")

        serving_size_ml = to_number(extraction.get("serving_size_ml"))
        if serving_size_ml is not None:
            if MIN_PLAUSIBLE_SERVING_ML <= serving_size_ml <= MAX_PLAUSIBLE_SERVING_ML:
                scaled = build(per_serving)
                factor = 100.0 / serving_size_ml
                scaled = {k: (v * factor if v is not None else None) for k, v in scaled.items()}
                return (scaled,
                        f"per_serving scaled to per_100g via serving_size_ml={serving_size_ml} "
                        f"(1 mL ≈ 1 g approximation)",
                        approximated, rejected)
            rejected.append(f"serving_size_ml={serving_size_ml} outside plausible range "
                             f"[{MIN_PLAUSIBLE_SERVING_ML}, {MAX_PLAUSIBLE_SERVING_ML}], ignored")

    return None, None, approximated, rejected


def compute_nutriscore(extraction):
    """
    Compute the Nutrition Index for one extraction result.

    Returns a dict with:
      computable: bool - False only when there wasn't enough information
        to normalize to a per-100g basis at all (see normalize_to_per_100).
      basis_used: what normalize_to_per_100 actually used.
      per_100g: the normalized nutrient values fed into scoring.
      negative_points / positive_points / score / grade: the Nutri-Score
        breakdown, present only when computable.
      missing_fields: which of the 6 scored nutrients were null/unreadable
        and therefore treated as 0 for scoring purposes. This is a
        generosity, not a certainty - a missing negative nutrient (e.g.
        unreadable sodium) being treated as 0 can only make the grade look
        BETTER than the true label would, never worse. Callers should
        treat a grade with non-empty missing_fields as provisional.
      approximated_fields: which values were parsed from a bound string
        like "<1" rather than an exact printed number.
      rejected_values: any serving-size value that was thrown out for
        being outside a plausible range rather than trusted (e.g. a
        misread 230g serving) - see normalize_to_per_100.
      caveats: notes about known simplifications in this implementation
        (see module docstring) that apply to every score, not just this one.
    """
    per_100, basis_used, approximated, rejected = normalize_to_per_100(extraction)

    result = {
        "computable": per_100 is not None,
        "basis_used": basis_used,
        "per_100g": per_100,
        "missing_fields": [],
        "approximated_fields": approximated,
        "rejected_values": rejected,
        "caveats": [
            "Approximates classic (pre-2023) Nutri-Score for general foods only.",
            "No credit for fruit/vegetable/nut/legume content - not derivable from a "
            "nutrition-facts table alone, so that positive-points component is always 0.",
        ],
    }

    if per_100 is None:
        result["error"] = (
            "cannot normalize to a per-100g basis: no per_100g/per_100ml block, and "
            "per_serving has no serving_size_g/ml (plausible or otherwise) to convert it"
        )
        return result

    missing = [f for f in REQUIRED_FIELDS if per_100[f] is None]
    result["missing_fields"] = missing
    values = {f: (per_100[f] if per_100[f] is not None else 0.0) for f in REQUIRED_FIELDS}

    energy_points = _points_for(values["energy_kcal"], ENERGY_KCAL_TABLE)
    satfat_points = _points_for(values["saturated_fat_g"], SAT_FAT_G_TABLE)
    sugar_points = _points_for(values["total_sugars_g"], SUGAR_G_TABLE)
    sodium_points = _points_for(values["sodium_mg"], SODIUM_MG_TABLE)
    negative_points = energy_points + satfat_points + sugar_points + sodium_points

    fiber_points = _points_for(values["dietary_fiber_g"], FIBER_G_TABLE)
    protein_points = _points_for(values["protein_g"], PROTEIN_G_TABLE)
    fruit_veg_nuts_points = 0  # always 0 - see module docstring

    # Classic Nutri-Score rule: protein points only count if negative_points
    # < 11, or if fruit/veg/nuts points are maxed out (5) - which they never
    # are here, since we don't compute that component at all.
    if negative_points < 11 or fruit_veg_nuts_points == 5:
        positive_points = fiber_points + protein_points + fruit_veg_nuts_points
    else:
        positive_points = fiber_points + fruit_veg_nuts_points

    score = negative_points - positive_points
    grade = _grade_for(score)

    result.update({
        "points": {
            "energy": energy_points,
            "saturated_fat": satfat_points,
            "sugar": sugar_points,
            "sodium": sodium_points,
            "fiber": fiber_points,
            "protein": protein_points,
            "fruit_veg_nuts": fruit_veg_nuts_points,
        },
        "negative_points": negative_points,
        "positive_points": positive_points,
        "score": score,
        "grade": grade,
    })
    return result


def score_extraction_result(extraction_result):
    """
    Convenience wrapper for the shape src/extraction/groq_extractor.py's
    results are stored in: {"success": bool, "data": <extraction>, ...}.
    Returns the same shape compute_nutriscore does, or an error dict if the
    extraction itself failed (nothing to score).
    """
    if not extraction_result.get("success"):
        return {
            "computable": False,
            "error": f"extraction was not successful: {extraction_result.get('error')}",
        }
    return compute_nutriscore(extraction_result["data"])


NUTRITION_DIR = Path("output/nutrition")
SCORES_DIR = Path("output/scores")


def _print_score(name, score):
    print(f"\n=== {name} ===")
    if not score.get("computable"):
        print(f"Not computable: {score.get('error')}")
        if score.get("rejected_values"):
            print(f"Rejected implausible values: {score['rejected_values']}")
        return
    print(f"Basis used: {score['basis_used']}")
    print(f"Grade: {score['grade']}  (score={score['score']}, "
          f"negative={score['negative_points']}, positive={score['positive_points']})")
    if score["missing_fields"]:
        print(f"Provisional - missing/unreadable fields treated as 0: {score['missing_fields']}")
    if score["approximated_fields"]:
        print(f"Approximated from a bound value (e.g. \"<1\"): {score['approximated_fields']}")
    if score.get("rejected_values"):
        print(f"Rejected implausible serving-size value(s): {score['rejected_values']}")


def _print_pipeline_report(image_path, extraction_result, score, nutrition_path, score_path):
    """Structured, step-by-step terminal report for the full detect -> crop -> Groq -> score
    pipeline on one image."""
    bar = "=" * 60
    print(f"\n{bar}\nImage: {image_path}\n{bar}")

    print("\n[1/5] YOLO Detection")
    confidence = extraction_result.get("confidence")
    if confidence is None:
        print("  No nutrition_table detected. Stopping - Groq was not called.")
        print(bar)
        return
    print(f"  Detected: nutrition_table  (confidence={confidence:.3f})")
    print(f"  Box: {tuple(round(v, 1) for v in extraction_result['box'])}")

    print(f"\n[2/5] Groq Extraction ({extraction_result['model']})")
    if not extraction_result["success"]:
        print(f"  FAILED: {extraction_result['error']}")
        print(bar)
        return
    if extraction_result.get("fallback_used"):
        print(f"  (primary model was rate-limited, fell back to {extraction_result['model']})")
    print("  Success")
    print(json.dumps(extraction_result["data"], indent=2))
    if extraction_result["issues"]:
        print("  Issues:", extraction_result["issues"])

    print("\n[3/5] Dietary Suitability (Groq's judgment, not a transcribed fact)")
    suitability = extraction_result["data"].get("suitability") or {}
    suitable_for = suitability.get("generally_suitable_for") or []
    caution_for = suitability.get("caution_or_avoid_for") or []
    if suitable_for:
        print(f"  Generally suitable for: {', '.join(suitable_for)}")
    if caution_for:
        print("  Caution or avoid for:")
        for entry in caution_for:
            print(f"    - {entry.get('group')}: {entry.get('reason')}")
    if not suitable_for and not caution_for:
        print("  (no suitability judgment given)")
    print(f"  {suitability.get('disclaimer', '')}")

    print("\n[4/5] Saved outputs")
    print(f"  Crop:            {extraction_result['crop_path']}")
    print(f"  Extraction JSON: {nutrition_path}")
    print(f"  Score JSON:      {score_path}")

    print("\n[5/5] Nutrition Index")
    if not score.get("computable"):
        print(f"  Not computable: {score.get('error')}")
        if score.get("rejected_values"):
            print(f"  Rejected implausible values: {score['rejected_values']}")
        print(bar)
        return
    print(f"  Grade: {score['grade']}")
    print(f"  Score: {score['score']}  (negative={score['negative_points']}, "
          f"positive={score['positive_points']})")
    print(f"  Basis: {score['basis_used']}")
    p = score["points"]
    print(f"  Points - energy:{p['energy']} sat_fat:{p['saturated_fat']} sugar:{p['sugar']} "
          f"sodium:{p['sodium']} | fiber:{p['fiber']} protein:{p['protein']} "
          f"fruit_veg_nuts:{p['fruit_veg_nuts']}")
    if score["missing_fields"]:
        print(f"  Provisional - unreadable, treated as 0: {score['missing_fields']}")
    if score["approximated_fields"]:
        print(f"  Approximated from a bound value: {score['approximated_fields']}")
    if score.get("rejected_values"):
        print(f"  Rejected implausible serving-size value(s): {score['rejected_values']}")
    print(bar)


def run_pipeline_on_image(image_path, yolo_model, client, groq_model=None,
                           conf=None, nutrition_dir=NUTRITION_DIR, scores_dir=SCORES_DIR):
    """
    The full Part 1 -> 2 -> 3 pipeline for one image: detect, crop (saved by
    extract_nutrition), extract via Groq, score. Persists the extraction
    result and the score to their own output/ subdirectories (crops already
    land in output/crops/ via extract_nutrition) and prints a structured
    step-by-step report. Safe to call repeatedly - callers decide whether to
    skip already-processed images (see run_batch_pipeline).
    """
    from src.detection.detect import DEFAULT_CONF
    from src.extraction.groq_extractor import DEFAULT_GROQ_MODEL, extract_nutrition

    conf = DEFAULT_CONF if conf is None else conf
    groq_model = DEFAULT_GROQ_MODEL if groq_model is None else groq_model
    image_path = Path(image_path)
    nutrition_dir, scores_dir = Path(nutrition_dir), Path(scores_dir)
    nutrition_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    extraction_result = extract_nutrition(client, yolo_model, image_path, groq_model, conf=conf)

    nutrition_path = nutrition_dir / f"{image_path.stem}.json"
    nutrition_path.write_text(json.dumps(extraction_result, indent=2))

    score = score_extraction_result(extraction_result)
    score_path = scores_dir / f"{image_path.stem}.json"
    score_path.write_text(json.dumps(score, indent=2))

    _print_pipeline_report(image_path, extraction_result, score, nutrition_path, score_path)
    return extraction_result, score


def run_batch_pipeline(in_dir=None, nutrition_dir=NUTRITION_DIR, scores_dir=SCORES_DIR):
    from ultralytics import YOLO
    from src.detection.detect import DEFAULT_MODEL as DEFAULT_YOLO_MODEL
    from src.detection.detect import INPUT_DIR, IMAGE_EXTENSIONS
    from src.extraction.groq_extractor import get_groq_client

    in_dir = Path(in_dir) if in_dir else INPUT_DIR
    scores_dir = Path(scores_dir)
    images = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    already_done = {p.stem for p in scores_dir.glob("*.json")} if scores_dir.exists() else set()
    todo = [p for p in images if p.stem not in already_done]

    if not images:
        print(f"No images found in {in_dir}/")
        return
    if not todo:
        print(f"All {len(images)} image(s) in {in_dir}/ already have output in {scores_dir}/")
        return

    client = get_groq_client()
    yolo_model = YOLO(DEFAULT_YOLO_MODEL)
    for image_path in todo:
        run_pipeline_on_image(image_path, yolo_model, client, nutrition_dir=nutrition_dir, scores_dir=scores_dir)


def run_batch(nutrition_dir=NUTRITION_DIR, scores_dir=SCORES_DIR):
    """Score-only batch mode: re-scores existing extraction JSON in nutrition_dir without
    calling YOLO or Groq again. Useful after changing the scoring algorithm."""
    nutrition_dir, scores_dir = Path(nutrition_dir), Path(scores_dir)
    files = sorted(nutrition_dir.glob("*.json")) if nutrition_dir.exists() else []
    if not files:
        print(f"No extraction results found in {nutrition_dir}/ "
              f"(run `python -m src.scoring.nutriscore` first to run the full pipeline)")
        return

    scores_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        extraction_result = json.loads(path.read_text())
        score = score_extraction_result(extraction_result)
        out_path = scores_dir / path.name
        out_path.write_text(json.dumps(score, indent=2))
        _print_score(path.stem, score)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Full pipeline: YOLO detection -> Groq extraction -> Nutrition Index, "
                     "printed as a structured terminal report.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Batch mode (default): runs every image in input/ through the full pipeline (skips images
that already have a score in output/scores/), saving crops to output/crops/, extraction
JSON to output/nutrition/, and scores to output/scores/.

    python -m src.scoring.nutriscore

Full pipeline on one photo:

    python -m src.scoring.nutriscore input/lays.jpg

Re-score already-extracted JSON without calling YOLO/Groq again (e.g. after a scoring
algorithm change):

    python -m src.scoring.nutriscore --rescore
    python -m src.scoring.nutriscore --json output/nutrition/lays.json
""",
    )
    parser.add_argument("image", type=Path, nargs="?", default=None,
                         help="Path to a single product photo. Omit to batch-process everything in input/.")
    parser.add_argument("--json", type=Path, default=None, help="Score-only: an existing extraction result JSON file")
    parser.add_argument("--rescore", action="store_true",
                         help="Score-only batch: re-score everything already in output/nutrition/")
    args = parser.parse_args()

    if args.json is not None:
        extraction_result = json.loads(args.json.read_text())
        score = score_extraction_result(extraction_result)
        _print_score(args.json.stem, score)
        return

    if args.rescore:
        run_batch()
        return

    if args.image is not None:
        from ultralytics import YOLO
        from src.detection.detect import DEFAULT_MODEL as DEFAULT_YOLO_MODEL
        from src.extraction.groq_extractor import get_groq_client

        yolo_model = YOLO(DEFAULT_YOLO_MODEL)
        client = get_groq_client()
        run_pipeline_on_image(args.image, yolo_model, client)
        return

    run_batch_pipeline()


if __name__ == "__main__":
    main()
