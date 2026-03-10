from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Set
import json


def generate_analytics(
    template_names: Iterable[str],
    matched_areas_by_name: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute coverage metrics between template areas and detected areas.
    """
    template_set: Set[str] = set(template_names)
    detected_set: Set[str] = set(matched_areas_by_name.keys())

    matched = sorted(template_set & detected_set)
    missing = sorted(template_set - detected_set)
    extra = sorted(detected_set - template_set)

    # Duplicates: multiple names mapped to the same polygon (same coordinates list)
    coord_to_names: Dict[tuple, List[str]] = {}
    for name, area in matched_areas_by_name.items():
        coords = tuple(area.get("coordinates", []) or [])
        coord_to_names.setdefault(coords, []).append(name)

    duplicates: List[str] = []
    for names in coord_to_names.values():
        if len(names) > 1:
            duplicates.extend(sorted(names))

    report: Dict[str, Any] = {
        "total_template": len(template_set),
        "matched": len(matched),
        "missing": missing,
        "extra": extra,
        "duplicates": sorted(set(duplicates)),
    }
    return report


def save_analytics(report: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)


def print_analytics_summary(report: Dict[str, Any]) -> None:
    print("---- ANALYTICS ----")
    print("Total template areas:", report.get("total_template", 0))
    print("Matched:", report.get("matched", 0))
    missing = report.get("missing") or []
    extra = report.get("extra") or []
    duplicates = report.get("duplicates") or []
    print("Missing:", len(missing))
    print("Extra:", len(extra))
    print("Duplicates:", len(duplicates))

