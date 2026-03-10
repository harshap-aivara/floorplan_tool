from __future__ import annotations

from typing import Dict, Any, Set


def validate_against_template(
    template_areas: Dict[str, Dict[str, Any]],
    matched_areas_by_name: Dict[str, Dict[str, Any]],
) -> None:
    """
    Compare expected areas from the template against detected label→polygon matches
    and print a small validation report.
    """
    template_names: Set[str] = set(template_areas.keys())
    detected_names: Set[str] = set(matched_areas_by_name.keys())

    missing_areas = sorted(template_names - detected_names)
    extra_areas = sorted(detected_names - template_names)

    print("Validation report:")
    print("  Expected areas:", len(template_names))
    print("  Detected areas:", len(detected_names))
    print("  Missing areas:", len(missing_areas))
    print("  Extra areas:", len(extra_areas))

    if missing_areas:
        print("  Missing area names (in template, not detected):")
        for name in missing_areas[:50]:
            print("   -", name)
        if len(missing_areas) > 50:
            print(f"   ... {len(missing_areas) - 50} more")

    if extra_areas:
        print("  Extra area names (detected, not in template):")
        for name in extra_areas[:50]:
            print("   -", name)
        if len(extra_areas) > 50:
            print(f"   ... {len(extra_areas) - 50} more")

