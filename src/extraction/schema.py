"""
JSON schema for structured nutrition-table extraction (Part 2).

This is intentionally a plain-dict schema (no pydantic dependency) - the
project stays dependency-light, and the validation this stage actually
needs (known keys, right nesting, safe defaults) doesn't require a schema
library. If Part 3's scoring logic later needs stricter typed access, this
is the one place to upgrade.

Design notes, matching the extraction rules this schema has to survive:

- A single nutrient value can be a number, the literal string "unknown"/
  a range like "<1" (the label truly says "less than 1 gram" - collapsing
  that to 0 would fabricate a value the model never rejected but also
  never confirmed), or null (not present / not readable). Never coerce
  between these - preserving the distinction *is* the point.
- A label can show per-serving values, per-100g/ml values, or both. Both
  are kept side by side rather than one overwriting the other.
- serving_size / serving_size_unit preserve whatever unit the label states
  as the primary serving (e.g. "1", "oz.", or "1 1/4", "cup"). serving_size_g
  is separate: the metric gram-equivalent almost every label also prints in
  parentheses (e.g. "1 oz. (28g)" -> serving_size_g: 28), captured
  specifically so per-serving values can be normalized to a per-100g basis
  (Part 3's Nutri-Score needs this) without having to parse the freeform
  serving_size string. Left null when the label doesn't print one.
  serving_size_ml is the same idea for liquids (e.g. "1 Tbsp (15 mL)" ->
  serving_size_ml: 15) - a label prints at most one of serving_size_g /
  serving_size_ml, never both.
- suitability is Groq's own judgment call about who the product's nutrient
  profile suggests should or shouldn't eat it (age group, gender,
  illness/complications) - unlike every other field in this schema, this
  is NOT a transcription of anything printed on the label. It's inherently
  subjective LLM output, not a deterministic fact, and disclaimer is always
  forced to a fixed string by validate_and_normalize regardless of what the
  model wrote, so it's never missing and never phrased in a way that
  understates it.
"""

SUITABILITY_DISCLAIMER = (
    "This is a general observation based on the nutrition facts label only, not medical "
    "advice or a personalized recommendation. Consult a doctor or registered dietitian for "
    "guidance specific to any individual, especially children, pregnancy, or a diagnosed "
    "medical condition."
)

NUTRIENT_FIELDS = [
    "energy_kcal",
    "energy_kj",
    "total_fat_g",
    "saturated_fat_g",
    "trans_fat_g",
    "cholesterol_mg",
    "sodium_mg",
    "total_carbohydrate_g",
    "dietary_fiber_g",
    "total_sugars_g",
    "added_sugars_g",
    "protein_g",
]

NUTRITION_BASIS_VALUES = {"per_serving", "per_100g", "per_100ml", "both", "unknown"}


def empty_nutrient_block():
    """A block of all-null nutrient fields - the shape Groq is asked to fill in."""
    return {field: None for field in NUTRIENT_FIELDS}


def empty_suitability():
    return {
        "generally_suitable_for": [],
        "caution_or_avoid_for": [],
        "disclaimer": SUITABILITY_DISCLAIMER,
    }


def empty_extraction():
    """The full extraction schema, every field null/absent - the shape returned
    when nothing could be read at all."""
    return {
        "nutrition_basis": "unknown",
        "serving_size": None,
        "serving_size_unit": None,
        "serving_size_g": None,
        "serving_size_ml": None,
        "per_serving": None,
        "per_100g": None,
        "per_100ml": None,
        "suitability": empty_suitability(),
    }


def validate_and_normalize(data):
    """
    Take whatever dict Groq's JSON response decoded to and coerce it into
    the canonical shape: known top-level keys only, missing nutrient fields
    filled with null rather than silently dropped, unrecognized
    nutrition_basis values downgraded to "unknown" rather than trusted.

    Returns (normalized_dict, list_of_issues). issues is empty when the
    input already matched the schema; it's never fatal - the caller decides
    whether an issue-laden result still counts as a "success".
    """
    issues = []
    if not isinstance(data, dict):
        return empty_extraction(), [f"top-level response was not a JSON object: {type(data).__name__}"]

    out = empty_extraction()

    basis = data.get("nutrition_basis", "unknown")
    if basis not in NUTRITION_BASIS_VALUES:
        issues.append(f"unrecognized nutrition_basis {basis!r}, downgraded to 'unknown'")
        basis = "unknown"
    out["nutrition_basis"] = basis

    out["serving_size"] = data.get("serving_size")
    out["serving_size_unit"] = data.get("serving_size_unit")
    out["serving_size_g"] = data.get("serving_size_g")
    out["serving_size_ml"] = data.get("serving_size_ml")

    for block_name in ("per_serving", "per_100g", "per_100ml"):
        block = data.get(block_name)
        if block is None:
            continue
        if not isinstance(block, dict):
            issues.append(f"{block_name} was not a JSON object, dropped")
            continue
        normalized_block = empty_nutrient_block()
        for field in NUTRIENT_FIELDS:
            if field in block:
                normalized_block[field] = block[field]
        unknown_keys = set(block) - set(NUTRIENT_FIELDS)
        if unknown_keys:
            issues.append(f"{block_name} had unrecognized fields, ignored: {sorted(unknown_keys)}")
        out[block_name] = normalized_block

    out["suitability"] = _normalize_suitability(data.get("suitability"), issues)

    return out, issues


def _normalize_suitability(raw, issues):
    """
    Normalize Groq's suitability judgment. Unlike the nutrient fields, this
    content is the model's own reasoning rather than a transcription, so
    normalization here is about shape-safety (never crash or propagate
    garbage), not preserving printed values. The disclaimer is always the
    fixed SUITABILITY_DISCLAIMER string - never taken from the model - so it
    can never be missing, watered down, or phrased away.
    """
    out = empty_suitability()
    if raw is None:
        return out
    if not isinstance(raw, dict):
        issues.append(f"suitability was not a JSON object, dropped: {type(raw).__name__}")
        return out

    suitable = raw.get("generally_suitable_for")
    if isinstance(suitable, list):
        out["generally_suitable_for"] = [str(item) for item in suitable]
    elif suitable is not None:
        issues.append("suitability.generally_suitable_for was not a list, dropped")

    caution = raw.get("caution_or_avoid_for")
    if isinstance(caution, list):
        normalized_caution = []
        for entry in caution:
            if isinstance(entry, dict) and "group" in entry:
                normalized_caution.append({
                    "group": str(entry.get("group")),
                    "reason": str(entry.get("reason")) if entry.get("reason") is not None else None,
                })
            else:
                issues.append(f"suitability.caution_or_avoid_for entry missing 'group', dropped: {entry!r}")
        out["caution_or_avoid_for"] = normalized_caution
    elif caution is not None:
        issues.append("suitability.caution_or_avoid_for was not a list, dropped")

    # disclaimer is intentionally never read from raw - always the fixed text.
    return out
