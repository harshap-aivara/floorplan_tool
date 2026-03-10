from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def _polygon_to_coordinates_value(
    polygon: List[tuple[int, int]],
    *,
    dpi: int = 300,
) -> str:
    """
    Convert polygon vertices from image pixels to a single coordinates string:
    "x~y,x~y,..." using the same pixels→points convention as csv_generator.
    """
    scale = 72 / dpi
    parts: List[str] = []
    for x, y in polygon:
        pt_x = round(x * scale)
        pt_y = round(y * scale)
        parts.append(f"{pt_x}~{pt_y}")
    return ",".join(parts)


def fill_template_coordinates(
    template_rows: List[Dict[str, Any]],
    matched_areas_by_name: Dict[str, Dict[str, Any]],
    *,
    dpi: int = 300,
) -> List[Dict[str, Any]]:
    """
    For each template row:
      - find a matched polygon by normalized name
      - if found, update only the 'coordinates' column
      - otherwise leave the row unchanged

    Column order and all other values remain exactly as in the template.
    """
    updated: List[Dict[str, Any]] = []

    for row in template_rows:
        raw_name = (row.get("name") or "").strip()
        key = raw_name.upper()

        match = matched_areas_by_name.get(key)
        if match:
            polygon = match.get("coordinates", []) or []
            row["coordinates"] = _polygon_to_coordinates_value(polygon, dpi=dpi)

        updated.append(row)

    return updated

