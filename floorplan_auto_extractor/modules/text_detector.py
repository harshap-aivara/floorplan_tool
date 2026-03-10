from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pytesseract
import re
import string
from pytesseract import Output

# Use Windows default install path if Tesseract is not on PATH
_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if Path(_TESSERACT_PATH).is_file():
    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_PATH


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


def clean_ocr_text(text: str) -> str:
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text.upper()


def valid_label(text: str) -> bool:
    cleaned = clean_ocr_text(text)

    # Ignore short labels
    if len(cleaned) < 5:
        return False

    # Ignore labels that are only punctuation/whitespace
    if all(c in (string.punctuation + " \t") for c in cleaned):
        return False

    # Ignore common title-block phrases
    for phrase in _TITLE_BLOCK_PHRASES:
        if phrase in cleaned:
            return False

    # Keep only labels containing at least one keyword token
    tokens = set(cleaned.split())
    if not (tokens & _VALID_LABEL_KEYWORDS):
        return False

    return True


def detect_room_labels(image: np.ndarray) -> List[Dict[str, Any]]:
    """
    Detect room text labels and their approximate positions using OCR.

    Parameters
    ----------
    image : numpy.ndarray
        Floorplan image as a NumPy array (RGB or BGR).

    Returns
    -------
    list[dict]
        List of dictionaries with keys: 'text', 'x', 'y'.
    """
    if image.ndim == 3 and image.shape[2] == 3:
        # Assume BGR (OpenCV default) and convert to RGB for Tesseract
        rgb = image[:, :, ::-1]
    else:
        rgb = image

    # Preprocess for better OCR: grayscale + Otsu threshold
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    data = pytesseract.image_to_data(thresh, output_type=Output.DICT)

    # 1. Collect OCR words with bounding boxes (and confidence filter)
    words: List[Dict[str, Any]] = []
    n = len(data["text"])
    for i in range(n):
        text = data["text"][i].strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except ValueError:
            continue
        if conf < 60.0:
            continue

        left = int(data["left"][i])
        top = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])
        cx = left + w // 2
        cy = top + h // 2

        words.append({
            "text": text,
            "x": cx,
            "y": cy,
            "left": left,
            "top": top,
            "width": w,
            "height": h,
        })

    if not words:
        return []

    # 2. Group words on the same horizontal line: abs(y1 - y2) < 40
    words_sorted_by_y = sorted(words, key=lambda w: w["y"])
    groups: List[List[Dict[str, Any]]] = []
    current_group = [words_sorted_by_y[0]]

    for w in words_sorted_by_y[1:]:
        if abs(w["y"] - current_group[-1]["y"]) < 40:
            current_group.append(w)
        else:
            groups.append(current_group)
            current_group = [w]
    groups.append(current_group)

    # 3 & 4. Within each group sort by x, then split by large X gaps to avoid
    # merging unrelated labels that happen to share a similar Y.
    labels: List[Dict[str, Any]] = []
    gap_px = 120  # tuned to stop cross-room merges on large drawings
    for group in groups:
        group_sorted_by_x = sorted(group, key=lambda w: w["x"])

        segments: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        prev_right: int | None = None

        for w in group_sorted_by_x:
            left = int(w["left"])
            right = left + int(w["width"])
            if prev_right is None or (left - prev_right) <= gap_px:
                current.append(w)
            else:
                if current:
                    segments.append(current)
                current = [w]
            prev_right = right
        if current:
            segments.append(current)

        for seg in segments:
            merged_text_raw = " ".join(w["text"] for w in seg).strip()
            if not merged_text_raw:
                continue
            merged_text = clean_ocr_text(merged_text_raw)
            if not valid_label(merged_text):
                continue

            x_avg = sum(w["x"] for w in seg) / len(seg)
            y_avg = sum(w["y"] for w in seg) / len(seg)
            labels.append({
                "text": merged_text,
                "x": int(round(x_avg)),
                "y": int(round(y_avg)),
            })

    return labels

