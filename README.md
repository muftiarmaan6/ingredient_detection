# Ingredient Detection

A computer-vision pipeline that takes a photograph of a packaged food product
and extracts its ingredient list.

```text
Product Image → YOLO → Ingredients Section Detection → Crop → OCR → Raw Text → Parsing → Structured Ingredient List
```

YOLO is responsible only for locating the ingredient-information region on
the package. OCR reads the text within that region. A separate parsing step
converts the raw OCR text into a structured ingredient list.

See [CLAUDE.md](claude.md) for the full project specification and phased
development plan.

## Status: Phase 0 — Project Setup (complete)

The development environment and project skeleton have been created. No
dataset, annotations, or trained models exist yet.

### Environment

- Python 3.14.6 (`.venv`, created with `python3 -m venv .venv`)
- Ultralytics 8.4.127 (YOLO11 and YOLO12 architectures both verified to load)
- PyTorch 2.13.0 with MPS (Apple Silicon GPU) backend available
- Tesseract 5.5.2 + `pytesseract` for OCR
- `requests` / `tqdm` for future Open Food Facts data collection

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Known environment issue**: on this machine (Python 3.14.6 + Homebrew
> OpenSSL 3.6.2), `pip` fails with `SSLError: NO_CERTIFICATE_OR_CRL_FOUND`
> when it tries to hit PyPI — a bug in pip's own bundled SSL/truststore
> handling, not a real certificate problem (`requests` and `curl` both work
> fine in the same environment). Work around it with:
> ```bash
> pip install -r requirements.txt --use-deprecated=legacy-certs \
>   --trusted-host pypi.org --trusted-host files.pythonhosted.org
> ```

> **Known environment issue**: this repo lives under `~/Desktop`, which has
> iCloud "Desktop & Documents Folders" sync enabled, and the disk is
> currently ~94% full. macOS's "Optimize Mac Storage" evicts local copies of
> synced files to reclaim space, sometimes moments after they're written —
> so a freshly downloaded file can transiently fail to read (`PIL` raises
> "cannot identify image file", `pip`'s cert bundle briefly reads as size-0
> or empty, etc). Data scripts in this repo retry-on-read to absorb this,
> but if you hit similar transient I/O errors, force a re-read/materialize
> with `cat <path> > /dev/null` and retry, or move the project outside the
> iCloud-synced Desktop folder to avoid it entirely.

### Project Structure

```text
ingredient-detection/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   ├── sampled/
│   ├── annotated/
│   └── final/
├── scripts/
├── notebooks/
├── models/
├── runs/
└── src/
    ├── detection/
    ├── ocr/
    └── parsing/
```

### Next Step

Phase 1 — sample Open Food Facts for products with usable ingredient
imagery. Not started.
