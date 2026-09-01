# Ingredient Detection

A computer-vision pipeline that takes a photograph of a packaged food
product and turns its nutrition facts label into a structured, scored
result — no manual data entry required.

```text
Product Photo
     │
     ▼
YOLO11n  ──────────────►  locates the nutrition_table region
     │
     ▼
Crop  ──────────────────►  the label, cropped out of the full photo
     │
     ▼
Groq Vision LLM  ───────►  reads the label into structured JSON
     │
     ▼
Nutri-Score Engine  ────►  deterministic A–E grade + suitability notes
```

## Status: Complete ✅

This is a **static, photo-in / result-out pipeline** — you run it on
individual images. There is no live camera / webcam feed component, and
none is planned for this project.

All three stages are built, tested, and working end-to-end:

| Stage | What it does | Technology |
|---|---|---|
| **1. Detection** | Finds the nutrition table on the package photo | YOLO11n (custom-trained) |
| **2. Extraction** | Reads the cropped label into structured JSON | Groq vision LLM (`qwen/qwen3.6-27b`, auto-fallback to `qwen/qwen3.8-27b` on rate limit) |
| **3. Scoring** | Computes a deterministic Nutri-Score grade (A–E) and a dietary suitability note | Local, rule-based — no LLM call, fully reproducible |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then set up your API key:

```bash
cp .env.example .env
# edit .env and paste in your GROQ_API_KEY (https://console.groq.com)
```

`.env` is gitignored — your key never gets committed.

---

## How to Use It

### 1. Add photos to `input/`

Drop one or more product photos into the `input/` folder. Any of these
formats work: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

```text
input/
├── lays.jpg
├── cereal_box.jpg
└── granola_bar.jpeg
```

### 2. Run the pipeline

**Process everything in `input/` at once (default mode):**

```bash
python -m src.scoring.nutriscore
```

**Process a single photo, anywhere on disk:**

```bash
python -m src.scoring.nutriscore input/lays.jpg
```

Each image goes through detection → crop → extraction → scoring, and a
step-by-step report prints to the terminal as it runs:

```text
============================================================
Image: input/lays.jpg
============================================================

[1/5] YOLO Detection
  Detected: nutrition_table  (confidence=0.823)
  Box: (134.2, 402.7, 611.9, 780.4)

[2/5] Groq Extraction (qwen/qwen3.6-27b)
  Success
  { ...full structured JSON... }

[3/5] Dietary Suitability (Groq's judgment, not a transcribed fact)
  Generally suitable for: adults, active individuals
  Caution or avoid for:
    - hypertension/kidney patients: high sodium content
  This is a general observation based on the nutrition facts label only, not
  medical advice or a personalized recommendation. Consult a doctor or
  registered dietitian for guidance specific to any individual, especially
  children, pregnancy, or a diagnosed medical condition.

[4/5] Saved outputs
  Crop:            output/crops/lays.jpg
  Extraction JSON: output/nutrition/lays.json
  Score JSON:      output/scores/lays.json

[5/5] Nutrition Index
  Grade: D
  Score: 11  (negative=16, positive=5)
  Basis: per_100g
============================================================
```

If an image already has a score saved in `output/scores/`, batch mode
skips it — safe to re-run after dropping in new photos without redoing
old ones.

### 3. Find your results in `output/`

```text
output/
├── crops/          # the cropped nutrition-table image for each input photo
├── nutrition/       # raw structured extraction, one JSON file per photo
└── scores/          # the computed Nutri-Score grade, one JSON file per photo
```

Each is named after the source image (`lays.jpg` → `lays.json` in both
`nutrition/` and `scores/`).

**`output/nutrition/<name>.json`** — what Groq read off the label:

```json
{
  "success": true,
  "model": "qwen/qwen3.6-27b",
  "fallback_used": false,
  "confidence": 0.823,
  "box": [134.2, 402.7, 611.9, 780.4],
  "crop_path": "output/crops/lays.jpg",
  "data": {
    "per_serving": { "energy_kcal": 160, "total_fat_g": 10, "...": "..." },
    "per_100g": { "energy_kcal": 536, "...": "..." },
    "per_100ml": null,
    "serving_size_g": 28,
    "suitability": {
      "generally_suitable_for": ["adults", "active individuals"],
      "caution_or_avoid_for": [
        { "group": "hypertension/kidney patients", "reason": "high sodium content" }
      ],
      "disclaimer": "This is a general observation based on the nutrition facts label only, not medical advice..."
    }
  },
  "issues": []
}
```

**`output/scores/<name>.json`** — the deterministic score computed from
the JSON above:

```json
{
  "computable": true,
  "basis_used": "per_100g",
  "grade": "D",
  "score": 11,
  "negative_points": 16,
  "positive_points": 5,
  "points": {
    "energy": 4, "saturated_fat": 3, "sugar": 0, "sodium": 9,
    "fiber": 0, "protein": 5, "fruit_veg_nuts": 0
  },
  "missing_fields": [],
  "approximated_fields": [],
  "rejected_values": []
}
```

### Other useful commands

```bash
# Run only YOLO detection (no Groq call) - draws the box + confidence on
# the photo and saves it, useful for sanity-checking the detector alone
python -m src.detection.detect input/lays.jpg

# Re-score everything in output/nutrition/ without re-calling YOLO/Groq
# (e.g. after tweaking the scoring formula)
python -m src.scoring.nutriscore --rescore

# Evaluate the trained YOLO model's miss rate over a full dataset split
python -m src.detection.detect --eval data/final/nutrition_table_detection/test/images
```

---

## What the Nutrition Index Means

Grades run **A (best) to E (worst)**, following the classic (pre-2023)
Nutri-Score formula: negative points for energy, saturated fat, sugar, and
sodium; positive points for fiber and protein. It's computed **entirely
locally, with no LLM involved** — the same JSON always produces the same
grade. It approximates official Nutri-Score (it can't account for
fruit/vegetable/nut content, since that requires reading the ingredients
list, which this pipeline doesn't do) — treat it as a solid, consistent
proxy rather than an official rating.

The **suitability note** (who should/shouldn't eat this) is different: it
*is* Groq's own subjective judgment based on the nutrient values, not a
deterministic calculation, and always carries a fixed medical disclaimer.

---

## Project Structure

```text
ingredient-detection/
├── README.md
├── requirements.txt
├── .env.example
├── input/                 # drop product photos here
├── output/
│   ├── crops/              # cropped nutrition-table images
│   ├── nutrition/          # structured extraction JSON
│   └── scores/             # Nutri-Score JSON
├── data/final/             # YOLO training dataset (train/valid/test)
├── models/, runs/          # trained weights + training run artifacts
└── src/
    ├── detection/           # Stage 1: YOLO detection
    ├── extraction/          # Stage 2: Groq vision extraction
    └── scoring/             # Stage 3: Nutri-Score scoring + CLI entry point
```

---

## Known Limitations

- The Nutri-Score formula omits the fruit/vegetable/nut/legume component
  (needs ingredients text, which this pipeline never reads) — grades run
  slightly generous for produce-heavy products.
- Extraction accuracy depends on photo quality: glare, blur, or a
  partially-cropped label will show up as `null`/missing fields in the
  output JSON rather than a silent wrong guess.
- If both Groq models are rate-limited at the same time, the pipeline
  reports the failure for that image rather than guessing — there is no
  third fallback tier.
