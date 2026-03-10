import csv
from pathlib import Path
from typing import Any, Dict, List


def export_to_csv(
    areas: List[Dict[str, Any]],
    output_file: str | Path,
    image_width_px: int,
    image_height_px: int,
    dpi: int = 300,
) -> None:
    """
    Legacy CSV export used when no template is provided.

    Writes a CSV in the original leafareas_1.csv-like format with one row
    per detected area and multiple coordinate columns.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    scale = 72 / dpi

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        max_vertices = max((len(a.get("coordinates", [])) for a in areas), default=0)

        header = [
            "processor_id",
            "root_area",
            "root_subarea",
            "root_sub_subarea",
            "code",
            "name",
        ] + ([""] * max_vertices)

        writer.writerow(header)

        for area in areas:
            name = area.get("name", "")
            coords = area.get("coordinates", [])

            pdf_vertices = []
            for x, y in coords:
                pt_x = round(x * scale)
                pt_y = round(y * scale)
                pdf_vertices.append(f"{pt_x}~{pt_y}")

            row = [
                "1",
                "dummy",
                "Floor 1",
                "Sheet 1",
                name,
                name,
            ]
            row += pdf_vertices
            if len(pdf_vertices) < max_vertices:
                row += [""] * (max_vertices - len(pdf_vertices))

            writer.writerow(row)


def write_csv_from_template(
    template_header: List[str],
    rows: List[Dict[str, Any]],
    output_file: str | Path,
) -> None:
    """
    Write rows using the exact header order from the template.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=template_header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
