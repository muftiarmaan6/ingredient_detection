# Annotation Guidelines — `ingredients_section`

Single-class YOLO detection dataset. This document is the operative
annotation policy referenced by CLAUDE.md Phase 3; the tool used to draw
boxes is Roboflow Annotate (or equivalent), with images sourced from
`data/raw/` and exported into `data/annotated/` in YOLO format.

## Class

```
0: ingredients_section
```

## What to box

- Draw one box around the region containing the ingredient list text
  (typically starting at "Ingredients:" and covering the full list).
- Keep the box tight around the ingredient text — not the whole panel or
  whole package.
- Include all text that is part of the ingredient list, including
  continuation lines that wrap across the panel.
- If the ingredients text is broken into two visually separate blocks
  (e.g. wraps around a fold or split by a printed rule), and they cannot be
  covered by a single reasonably tight box, prefer boxing only the primary
  contiguous block rather than drawing an oversized box that swallows
  unrelated text.

## What NOT to box

- Do not include nutrition facts tables, even if adjacent, unless the
  ingredient text is genuinely inseparable from them in the layout (e.g.
  interleaved in the same paragraph).
- Do not include allergen "Contains:" statements unless they are printed as
  a continuation of the same ingredient paragraph.
- Do not include brand logos, marketing copy, barcodes, or large areas of
  empty packaging.

## When to skip an image entirely

- The ingredient section is not visible/legible in the image at all —
  do not fabricate a box.
- The image is too blurry, too dark, or too low-resolution to make out
  where the ingredient text starts and ends.
- The image is a duplicate or near-duplicate of one already in the
  dataset (same product, same angle).

## Consistency rules

- One annotator's judgment call on a borderline case (e.g. box includes one
  extra line of nutrition text because it's not separable) should be applied
  the same way across the whole dataset, not decided ad hoc per image.
- Box coordinates must stay within image bounds (this is checked
  automatically by `scripts/verify_dataset.py`).
- Every image with a visible, legible ingredients section must have exactly
  one `ingredients_section` box. Images without one should not be labeled
  at all (excluded from the dataset), not labeled with an empty/placeholder
  box.

## Dataset format (Roboflow export target)

```
data/annotated/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

`data.yaml`:

```yaml
names:
  0: ingredients_section
train: train/images
val: valid/images
test: test/images
```

## Split policy

Split at the **product level** (by Open Food Facts product code), not by
individual image. All images belonging to the same product must land in the
same split, to avoid leaking near-identical photos between train and
validation/test. See CLAUDE.md Phase 10 for the rationale.
