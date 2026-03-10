# floorplan_auto_extractor

`floorplan_auto_extractor` is a tool for automatically extracting structured information from floorplan PDFs.
This repository currently contains the project structure and placeholder modules; the core logic will be added later.

## Project structure

- `main.py` – Entry point for the command-line interface.
- `modules/` – Package containing the core components:
  - `pdf_loader.py` – Load the first page of a PDF and convert it to an image.
  - `polygon_detector.py` – Detect polygonal regions (e.g., rooms) in the floorplan image.
  - `pdf_text_detector.py` – Extract room labels directly from PDF text objects (no OCR).
  - `polygon_matcher.py` – Match polygons to nearby text labels or metadata.
  - `csv_generator.py` – Generate CSV output summarizing the extracted data.
- `input/` – Input files, e.g. `reference_floorplan.pdf`.
- `output/` – Generated outputs (CSV, debug images, etc.).

## Prerequisites (Windows)

PDF loading uses `pdf2image`, which requires **Poppler**. Install and add to PATH:

- **Chocolatey:** `choco install poppler`
- **Manual:** [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases) — extract and add the `bin` folder to your PATH.

## Setup

### 1. Create virtual environment

```bash
python -m venv venv
```

### 2. Activate environment (Windows)

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

Place your reference floorplan PDF in the `input/` directory, for example:

- `input/reference_floorplan.pdf`

Then run:

```bash
python main.py input/reference_floorplan.pdf
```

If the file exists, you should see:

```text
Reference PDF received: input/reference_floorplan.pdf
```

If no argument is provided, the script will print usage instructions.

