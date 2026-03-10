from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .pdf_text_detector import clean_pdf_text


def load_template_csv(
    csv_path: str | Path,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """
    Load a template CSV and index rows by normalized area name.

    The "name" column is treated as the logical key. Its value is normalized
    using the same cleaning rules as OCR/PDF labels so that matching is
    robust to case and whitespace differences.

    Returns
    -------
    index_by_name:
        Mapping from normalized name -> {"row": original_row_dict}
    rows:
        List of row dicts in original file order.
    header:
        List of header column names in original order (coordinates column
        is required; if missing, it will be added at the end).
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Template CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []

        # Locate the logical "name" column (case-insensitive)
        lowered = [h.lower() if isinstance(h, str) else "" for h in header]
        if "name" not in lowered:
            raise ValueError(f"Template CSV missing 'name' column. Header: {header}")
        name_key = header[lowered.index("name")]

        # Ensure there is a coordinates column; if not present in the template,
        # append it once so we can write back coordinates while largely
        # preserving the original structure.
        if "coordinates" not in lowered:
            header.append("coordinates")

        index_by_name: Dict[str, Dict[str, Any]] = {}
        rows: List[Dict[str, Any]] = []

        for row in reader:
            # Make sure each row has a coordinates field (may be empty)
            row.setdefault("coordinates", "")
            rows.append(row)

            raw_name = (row.get(name_key) or "").strip()
            if not raw_name:
                continue
            key = clean_pdf_text(raw_name)
            if not key:
                continue

            index_by_name[key] = {"row": row}

    print("Template areas loaded:", len(index_by_name))
    return index_by_name, rows, header

