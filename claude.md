````markdown
# CLAUDE.md

# YOLO-Based Packaged Food Ingredient Extraction

## Project Goal

Build a computer-vision pipeline that takes a photograph of a packaged food product and extracts its ingredient list.

The project must explicitly use **YOLO** for the visual detection component.

The intended architecture is:

```text
Product Image
      ↓
YOLO
      ↓
Detect Ingredients Section
      ↓
Crop Detected Region
      ↓
OCR
      ↓
Raw Ingredient Text
      ↓
Text Processing / Parsing
      ↓
Structured Ingredient List
````

The project is primarily intended to learn and demonstrate:

* Large-scale dataset construction
* YOLO object detection
* Model-assisted annotation
* YOLO11 / YOLO12 experimentation
* OCR integration
* Dataset quality and evaluation
* End-to-end computer-vision pipeline design

---

# Core Problem Definition

The first YOLO model should NOT attempt to understand individual ingredients.

YOLO's first task is:

> **Locate the ingredient-information section on a packaged food product.**

Therefore, the initial YOLO dataset has only one class:

```text
0: ingredients_section
```

Example:

```text
┌─────────────────────────────────────┐
│                                     │
│          PACKAGED PRODUCT            │
│                                     │
│                                     │
│   ┌─────────────────────────────┐   │
│   │ INGREDIENTS: WHEAT FLOUR,   │   │
│   │ SUGAR, VEGETABLE OIL, ...   │   │
│   └─────────────────────────────┘   │
│                                     │
└─────────────────────────────────────┘
```

YOLO's job is to locate the rectangular region containing the ingredient information.

OCR is responsible for reading the text.

---

# Dataset Strategy

## Primary Data Source

Use **Open Food Facts** as the large-scale source of packaged-food product information and images.

Relevant resources:

* Open Food Facts Product Database
* Open Food Facts product images
* Open Food Facts ingredient information
* Open Food Facts image metadata

Do NOT download the entire multi-million-product dataset blindly.

The dataset must first be sampled and inspected.

---

# Dataset Construction Pipeline

```text
Open Food Facts
      ↓
Filter products with useful ingredient imagery
      ↓
Sample products
      ↓
Download relevant package images
      ↓
Inspect 100–200 images
      ↓
Confirm image quality and usefulness
      ↓
Create initial manually annotated dataset
      ↓
Train first YOLO model
      ↓
Use model for assisted annotation
      ↓
Human correction
      ↓
Expand dataset
      ↓
Retrain
```

---

# Phase 0 — Project Setup

## Objective

Create a clean development environment.

Verify:

* Python environment
* Ultralytics installation
* YOLO11 availability
* YOLO12 availability if required
* OCR library availability
* Dataset download utilities
* Local storage

The project should be reproducible.

Recommended structure:

```text
ingredient-yolo/
│
├── CLAUDE.md
├── README.md
│
├── data/
│   ├── raw/
│   ├── sampled/
│   ├── annotated/
│   └── final/
│
├── scripts/
│   ├── download_data.py
│   ├── inspect_data.py
│   ├── prepare_dataset.py
│   └── ...
│
├── notebooks/
│
├── models/
│
├── runs/
│
└── src/
    ├── detection/
    ├── ocr/
    └── parsing/
```

Do not create unnecessary files before they are needed.

---

# Phase 1 — Sample Open Food Facts

## Objective

Determine whether Open Food Facts provides sufficiently useful images for the YOLO task.

Build a small data-collection script.

Initially retrieve approximately:

```text
100–200 products
```

Do NOT attempt to download millions of images.

The script should attempt to identify products that have useful ingredient-related imagery.

Potential information of interest:

* Product barcode
* Product name
* Brand
* Product image URLs
* Ingredient image URLs
* Ingredient text
* Image metadata

Open Food Facts has specific image types such as:

* front
* ingredients
* nutrition
* packaging

Use the available metadata to identify useful products.

---

# Phase 2 — Dataset Inspection

## Objective

Visually inspect the sampled images before designing the final dataset.

Create a contact sheet or image gallery.

Inspect:

* Resolution
* Lighting
* Blur
* Text readability
* Package orientation
* Ingredient-section visibility
* Different package designs
* Different languages
* Different image backgrounds
* Camera angles
* Cropping
* Whether ingredient information is visible in the full image

The question to answer is:

> Can these images realistically be used to train a model to locate the ingredient section?

Do not proceed to large-scale collection until this is confirmed.

---

# Phase 3 — Define Annotation Rules

## Objective

Create a consistent annotation policy.

Initial class:

```text
ingredients_section
```

The bounding box should contain the relevant ingredient-list region.

Example:

```text
┌───────────────────────────────┐
│                               │
│        PRODUCT PACKAGE        │
│                               │
│  ┌─────────────────────────┐  │
│  │ INGREDIENTS:            │  │
│  │ Wheat flour, sugar...   │  │
│  └─────────────────────────┘  │
│                               │
└───────────────────────────────┘
```

## Annotation Rules

* Box the ingredient-information region.
* Keep the box reasonably tight.
* Include all text belonging to the ingredient list.
* Do not include unrelated nutrition information unless it overlaps inseparably.
* Do not include large areas of irrelevant packaging.
* Use the same rule across the dataset.
* If the ingredient section is not visible, do not create a fake annotation.
* If the image is unusable, exclude it.

---

# Phase 4 — Initial Manual Dataset

## Objective

Create the first high-quality YOLO training dataset manually.

Target:

```text
~1,000 manually annotated images
```

This is the initial seed dataset, not the final large dataset.

Use **Roboflow Annotate** or an equivalent annotation tool.

Dataset format:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
│
├── valid/
│   ├── images/
│   └── labels/
│
├── test/
│   ├── images/
│   └── labels/
│
└── data.yaml
```

`data.yaml` should contain:

```yaml
names:
  0: ingredients_section
```

---

# Phase 5 — Verify Annotations

Before training, programmatically and visually verify the dataset.

Check:

* Every image has the correct label file.
* No broken image paths.
* No invalid YOLO coordinates.
* Class ID is valid.
* Bounding boxes are inside image boundaries.
* Bounding boxes actually surround the ingredient section.
* No obvious annotation mistakes.

Create a visualization utility that overlays YOLO boxes on random images.

Do not train until annotation quality is acceptable.

---

# Phase 6 — First YOLO Model

## Objective

Train a baseline model using the manually annotated seed dataset.

Primary model:

```text
YOLO11
```

If the internship requires YOLO12 or comparison between versions, also evaluate:

```text
YOLO12
```

Do not choose a model purely because its version number is higher.

The first training run should establish a baseline.

Example:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.train(
    data="data.yaml",
    epochs=150,
    imgsz=640,
    device="mps"
)
```

Exact model and training parameters should be verified against the currently installed Ultralytics version before execution.

---

# Phase 7 — Training Analysis

## Objective

Understand whether the model learned to locate the ingredient section.

Track:

* Training loss
* Validation loss
* Precision
* Recall
* mAP50
* mAP50-95
* IoU
* Prediction examples

Do not judge the model solely by one metric.

Inspect actual predicted bounding boxes.

Important questions:

* Is the ingredient section localized correctly?
* Are boxes too large?
* Are boxes too small?
* Does the model detect irrelevant text?
* Does performance change with different packaging?
* Does the model fail on small text?
* Does it work on different orientations?

---

# Phase 8 — Model-Assisted Annotation

## Objective

Use the initial model to accelerate creation of a much larger dataset.

Do NOT blindly trust model predictions.

Pipeline:

```text
Initial manually labelled dataset
              ↓
          Train YOLO
              ↓
        Initial model
              ↓
       New raw images
              ↓
      Model predicts boxes
              ↓
       Human reviews boxes
              ↓
      ┌────────┴────────┐
      ↓                 ↓
    Correct            Wrong
      ↓                 ↓
   Accept              Fix
      └────────┬────────┘
               ↓
      Expanded dataset
```

This is the preferred strategy for scaling annotation.

The human remains responsible for final annotation quality.

---

# Phase 9 — Expand the Dataset

Once model-assisted annotation is working, expand the dataset significantly.

Potential target:

```text
10,000+
```

images, depending on available useful imagery and storage.

Do not force the dataset to reach a specific number if the additional images are poor quality or repetitive.

Prioritize:

* Diverse products
* Diverse brands
* Different package designs
* Different countries/languages where relevant
* Different camera angles
* Different lighting
* Different text sizes
* Different package materials
* Difficult examples
* Small ingredient sections
* Partially obscured sections

Avoid excessive near-duplicate images.

---

# Phase 10 — Class / Dataset Quality Analysis

Before final training, analyze:

* Number of images
* Number of annotations
* Resolution distribution
* Duplicate images
* Near-duplicate images
* Missing ingredient sections
* Annotation size distribution
* Train/validation/test leakage
* Product-level leakage

## Important

Do not place near-identical photos of the same product in both training and validation/test.

Ideally split at the **product level**, not merely at the image level.

Example:

```text
Product A
 ├── front photo
 ├── back photo
 └── angled photo

All should belong to the same split.
```

This gives a more realistic evaluation of generalization to unseen products.

---

# Phase 11 — Final YOLO Training

Train the final model on the expanded dataset.

Target:

```text
~150 epochs
```

150 epochs is a project requirement/experimental target, not a guarantee of optimal performance.

Monitor validation performance during training.

If performance plateaus early, document it rather than assuming more epochs automatically improve the model.

---

# Phase 12 — Final YOLO Evaluation

Evaluate the final model using a completely held-out test set.

Measure:

* Precision
* Recall
* mAP50
* mAP50-95
* IoU
* False positives
* False negatives

Also inspect qualitative predictions.

The final evaluation should answer:

> Can YOLO reliably locate the ingredient section on previously unseen product packaging?

---

# Phase 13 — OCR Integration

Once YOLO reliably detects the ingredient section, integrate OCR.

Pipeline:

```text
Full Product Image
        ↓
YOLO
        ↓
ingredients_section bounding box
        ↓
Crop
        ↓
Image preprocessing
        ↓
OCR
        ↓
Raw text
```

Potential OCR tools:

* PaddleOCR
* Tesseract
* EasyOCR

Choose based on accuracy and practical requirements.

Do not build the OCR system before the YOLO detection stage works reliably.

---

# Phase 14 — Ingredient Text Processing

OCR output may be messy.

Example:

```text
INGREDIENTS: WHEAT FLOUR, SUGAR,
VEGETABLE OIL, COCOA POWDER,
SALT...
```

Convert it into structured output:

```json
{
  "ingredients": [
    "Wheat flour",
    "Sugar",
    "Vegetable oil",
    "Cocoa powder",
    "Salt"
  ]
}
```

Handle:

* Line breaks
* OCR errors
* Punctuation
* Duplicate words
* Ingredient separators
* Parentheses
* Percentages
* Allergen emphasis

Do not over-engineer this stage initially.

---

# Final Architecture

```text
                 PRODUCT IMAGE
                       ↓
                     YOLO
                       ↓
            ingredients_section
                       ↓
                    CROP
                       ↓
              IMAGE PREPROCESSING
                       ↓
                    OCR
                       ↓
               RAW INGREDIENT TEXT
                       ↓
             TEXT CLEANING / PARSING
                       ↓
          STRUCTURED INGREDIENT LIST
```

---

# Final Project Objective

The finished system should accept an image of a packaged food product and produce:

```text
Detected ingredient section:
[bounding box]

Ingredients:
- Wheat flour
- Sugar
- Vegetable oil
- Cocoa powder
- Salt
```

The system should clearly separate:

### YOLO responsibility

**Locate the ingredient section.**

### OCR responsibility

**Read the text.**

### Text-processing responsibility

**Convert OCR output into a structured ingredient list.**

---

# Dataset Scaling Strategy

The final dataset should be built progressively.

```text
100–200
sample images
       ↓
dataset feasibility check
       ↓
~1,000
manual annotations
       ↓
baseline YOLO11
       ↓
model-assisted annotation
       ↓
10,000+
human-verified annotations
       ↓
final training
       ↓
~150 epochs
```

Do not attempt to manually annotate tens of thousands of images from the beginning.

---

# Model Strategy

## Baseline

Start with:

```text
YOLO11n
```

Use this to establish a baseline quickly.

## Scaling

If the dataset and compute justify it, experiment with larger variants:

```text
YOLO11s
YOLO11m
```

and/or YOLO12 if required by the internship.

Compare models using the same dataset and evaluation protocol.

Do not assume a larger model is automatically better.

---

# Hardware

Development machine:

* MacBook Air M4
* 16 GB RAM
* Apple Silicon

Use:

```text
device="mps"
```

when supported and appropriate.

If training becomes too slow or memory-constrained, document the limitation before changing the hardware/training strategy.

---

# Learning Requirements

This is a learning project.

For every major step, understand:

* What is happening?
* Why is it necessary?
* What does the model receive as input?
* What does it produce?
* What does each important parameter mean?
* What files are generated?
* How do we know the result is good?

Do not blindly copy commands.

---

# What NOT to Do

Do not:

* Download millions of images immediately.
* Train before inspecting the data.
* Treat Open Food Facts ingredient text as YOLO bounding-box annotations.
* Assume an `ingredients` image automatically provides a YOLO bounding box.
* Trust model-generated annotations without human verification.
* Put near-duplicate products/images across train and test splits.
* Train for 150 epochs simply because the number is large.
* Use YOLO to directly infer invisible ingredients.
* Build OCR before confirming that YOLO can reliably find the relevant region.
* Add unnecessary classes to the initial detector.

---

# Success Criteria

The project is complete when:

1. A large, diverse packaged-food dataset has been constructed.
2. YOLO annotations for the ingredient section have been created and verified.
3. A YOLO11/YOLO12 model can detect the ingredient section.
4. The model performs well on unseen products.
5. YOLO crops the correct region.
6. OCR successfully reads the ingredient text.
7. The text is converted into a structured ingredient list.
8. The complete pipeline works on new packaged products.

Final pipeline:

```text
Large Product Dataset
        ↓
Human + Model-Assisted Annotation
        ↓
YOLO11 / YOLO12
        ↓
Ingredient Section Detection
        ↓
OCR
        ↓
Text Processing
        ↓
Ingredient List
```

# Development Principle

Build this as an **iterative ML system**, not a single training run:

```text
Collect
  ↓
Inspect
  ↓
Annotate
  ↓
Train
  ↓
Evaluate
  ↓
Find failures
  ↓
Improve dataset
  ↓
Retrain
  ↓
Evaluate again
```

The dataset quality and evaluation methodology are as important as the model architecture.

```
```
