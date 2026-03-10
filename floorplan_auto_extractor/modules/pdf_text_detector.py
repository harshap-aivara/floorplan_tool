import re
import string
from pathlib import Path
from typing import Any, Dict, List

import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract
from pytesseract import Output

_VALID_LABEL_KEYWORDS = frozenset({
    "WS",
    "PASSAGE",
    "ROOM",
    "OFFICE",
    "HUDDLE",
    "FOCUS",
    "CONFERENCE",
    "LOCKERS",
    "PRINT",
    "SCRUM",
    "TOUCH",
    "PHONE",
    "COFFEE",
    "KITCHENETTE",
})

_TITLE_BLOCK_PHRASES = (
    "PROJECT",
    "LOCATION",
    "DATE",
    "SHEET",
    "CREATED",
    "FILE NAME",
    "LUTRON",
    "GRAPHICAL SEQUENCE",
    "GENERAL NOTES",
    "NOT FOR CONSTRUCTION",
)


def clean_pdf_text(text: str) -> str:
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text.upper()


def valid_label(text: str, *, min_length: int = 4) -> bool:
    cleaned = clean_pdf_text(text)

    if len(cleaned) < min_length:
        return False

    if all(c in (string.punctuation + " \t") for c in cleaned):
        return False

    for phrase in _TITLE_BLOCK_PHRASES:
        if phrase in cleaned:
            return False

    tokens = set(cleaned.split())
    if not (tokens & _VALID_LABEL_KEYWORDS):
        return False

    return True


def extract_pdf_text(pdf_path: str | Path, image_dpi: int = 300) -> List[Dict[str, Any]]:
    """
    Extract PDF text blocks from the first page using PyMuPDF and return candidates
    in image pixel coordinates for polygon matching.

    Notes
    -----
    - PyMuPDF coordinates are in PDF points (1/72 inch), origin is top-left with y down.
    - The raster image is produced at `image_dpi`, so conversion is:
        px = pt * (image_dpi / 72)
    """
    pdf_path = Path(pdf_path)
    scale = image_dpi / 72.0

    doc = fitz.open(str(pdf_path))
    try:
        page = doc[0]
        # Prefer word-level extraction so a single PDF "block" containing many
        # labels (e.g., multiple WS codes on one line) doesn't get merged.
        #
        # Each word item:
        #   (x0, y0, x1, y1, word, block_no, line_no, word_no)
        words = page.get_text("words")

        by_line: dict[tuple[int, int], list[tuple[float, float, float, float, str]]] = {}
        for x0, y0, x1, y1, w, block_no, line_no, _word_no in words:
            w = str(w).strip()
            if not w:
                continue
            key = (int(block_no), int(line_no))
            by_line.setdefault(key, []).append((float(x0), float(y0), float(x1), float(y1), w))

        labels: List[Dict[str, Any]] = []

        # Split lines into segments by large gaps (in PDF points)
        gap_pt = 12.0

        for _key, items in by_line.items():
            items_sorted = sorted(items, key=lambda t: t[0])  # x0

            segments: list[list[tuple[float, float, float, float, str]]] = []
            current: list[tuple[float, float, float, float, str]] = []
            prev_x1: float | None = None

            for x0, y0, x1, y1, w in items_sorted:
                if prev_x1 is None or (x0 - prev_x1) <= gap_pt:
                    current.append((x0, y0, x1, y1, w))
                else:
                    if current:
                        segments.append(current)
                    current = [(x0, y0, x1, y1, w)]
                prev_x1 = x1

            if current:
                segments.append(current)

            for seg in segments:
                merged_raw = " ".join(t[4] for t in seg)
                cleaned = clean_pdf_text(merged_raw)
                if not valid_label(cleaned):
                    continue

                sx0 = min(t[0] for t in seg)
                sy0 = min(t[1] for t in seg)
                sx1 = max(t[2] for t in seg)
                sy1 = max(t[3] for t in seg)

                cx_pt = (sx0 + sx1) / 2.0
                cy_pt = (sy0 + sy1) / 2.0

                labels.append({
                    "text": cleaned,
                    "x": int(round(cx_pt * scale)),
                    "y": int(round(cy_pt * scale)),
                    "bbox_pdf": (sx0, sy0, sx1, sy1),
                })

        return labels
    finally:
        doc.close()


def extract_ocr_labels_from_image(
    image_bgr: np.ndarray,
    min_confidence: int = 40,
) -> List[Dict[str, Any]]:
    """
    Extract room labels from a raster image using Tesseract OCR.

    The image is expected to be rendered from the named PDF at the same DPI
    as the polygon image so that pixel coordinates are comparable.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a BGR image (H,W,3)")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    data = pytesseract.image_to_data(
        gray,
        output_type=Output.DICT,
        config="--psm 6",
    )

    n = len(data.get("text", []))
    labels: List[Dict[str, Any]] = []

    for i in range(n):
        text_raw = data["text"][i]
        if not text_raw or not text_raw.strip():
            continue

        conf_list = data.get("conf")
        conf = -1.0
        if conf_list is not None and i < len(conf_list):
            conf_str = conf_list[i]
            try:
                conf = float(conf_str)
            except ValueError:
                conf = -1.0

        if conf >= 0 and conf < min_confidence:
            continue

        cleaned = clean_pdf_text(text_raw)
        if not valid_label(cleaned, min_length=4):
            continue

        left = int(data["left"][i])
        top = int(data["top"][i])
        width = int(data["width"][i])
        height = int(data["height"][i])

        if width <= 0 or height <= 0:
            continue

        cx = left + width / 2.0
        cy = top + height / 2.0

        labels.append(
            {
                "text": cleaned,
                "x": int(round(cx)),
                "y": int(round(cy)),
                "bbox": (left, top, left + width, top + height),
            }
        )

    return labels
