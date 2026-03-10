from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import pytesseract

from modules.analytics import generate_analytics, print_analytics_summary, save_analytics
from modules.csv_generator import export_to_csv, write_csv_from_template
from modules.plan_alignment import compute_translation_offset, translate_polygons
from modules.pdf_loader import load_pdf_first_page
from modules.pdf_text_detector import (
    clean_pdf_text,
    extract_ocr_labels_from_image,
    extract_pdf_text,
)
from modules.polygon_detector import (
    build_room_interior_mask,
    distance_transform_seeds,
    extract_green_mask,
    polygons_from_markers,
    watershed_markers,
)
from modules.polygon_matcher import match_labels_to_polygons
from modules.template_filler import fill_template_coordinates
from modules.template_loader import load_template_csv


def run_pipeline(
    clean_pdf: str | Path,
    named_pdf: str | Path,
    template_csv: str | Path | None,
    output_path: str | Path,
    *,
    save_debug_images: bool = False,
) -> str:
    """
    Run the full floorplan extraction pipeline and write the resulting CSV.

    Arguments
    ---------
    clean_pdf:
        Path to the clean (unlabeled) floorplan PDF.
    named_pdf:
        Path to the named/labeled floorplan PDF.
    template_csv:
        Optional path to a template CSV. Currently unused; kept for future
        validation/templating logic.
    output_path:
        Path where the final CSV should be written.
    save_debug_images:
        If True, saves intermediate debug images alongside the CSV.

    Returns
    -------
    str
        The path to the generated CSV file.
    """
    clean_pdf_path = Path(clean_pdf)
    named_pdf_path = Path(named_pdf)
    output_csv_path = Path(output_path)
    output_dir = output_csv_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Optional template CSV (for validation and coordinate filling)
    template_index: Dict[str, Dict[str, Any]] | None = None
    template_rows: list[dict[str, Any]] | None = None
    template_header: list[str] | None = None
    if template_csv is not None:
        template_index, template_rows, template_header = load_template_csv(template_csv)

    # Load both PDFs as high-resolution images (RGB) at the same DPI
    image_clean_rgb = load_pdf_first_page(clean_pdf_path)
    image_named_rgb = load_pdf_first_page(named_pdf_path)

    height_clean, width_clean = image_clean_rgb.shape[:2]
    height_named, width_named = image_named_rgb.shape[:2]

    # Convert RGB → BGR for OpenCV operations
    image_clean_bgr = cv2.cvtColor(image_clean_rgb, cv2.COLOR_RGB2BGR)
    image_named_bgr = cv2.cvtColor(image_named_rgb, cv2.COLOR_RGB2BGR)

    # Step 2: Detect polygons from the clean PDF only
    green_mask_clean = extract_green_mask(image_clean_bgr)
    room_mask = build_room_interior_mask(green_mask_clean)
    dist, sure_rooms = distance_transform_seeds(room_mask, thresh_ratio=0.75)
    markers = watershed_markers(image_clean_bgr, green_mask_clean, room_mask, sure_rooms)

    polygons_clean = polygons_from_markers(markers)
    print("Polygons detected:", len(polygons_clean))

    # Step 3: Automatically align the two PDFs (clean -> named) using translation
    offset_x, offset_y = compute_translation_offset(image_named_bgr, image_clean_bgr)

    # Step 4: Transform polygon coordinates into named-PDF space via translation
    polygons_named = translate_polygons(
        polygons_clean,
        offset_x,
        offset_y,
        width_named,
        height_named,
    )

    # Step 5: OCR labels from the named PDF image
    try:
        labels = extract_ocr_labels_from_image(image_named_bgr)
    except pytesseract.TesseractNotFoundError:
        labels = extract_pdf_text(named_pdf_path, image_dpi=300)

    print("Labels detected:", len(labels))

    # Map labels from named-image coordinates back to clean-image coordinates
    labels_clean: list[dict[str, Any]] = []
    for lbl in labels:
        x_named = int(lbl["x"])
        y_named = int(lbl["y"])
        x_clean = x_named - offset_x
        y_clean = y_named - offset_y
        if 0 <= x_clean < width_clean and 0 <= y_clean < height_clean:
            new_lbl = dict(lbl)
            new_lbl["x"] = x_clean
            new_lbl["y"] = y_clean
            labels_clean.append(new_lbl)

    # Step 6: Match labels to polygons (in clean-image space)
    matched = match_labels_to_polygons(polygons_clean, labels_clean)
    print("Matched areas (label -> polygon):", len(matched))

    # If no template is provided, fall back to legacy CSV export.
    if template_index is None or template_header is None or template_rows is None:
        export_to_csv(matched, output_csv_path, width_clean, height_clean)
        if save_debug_images:
            _save_debug_images(
                output_dir=output_dir,
                image_clean_bgr=image_clean_bgr,
                image_named_bgr=image_named_bgr,
                green_mask_clean=green_mask_clean,
                room_mask=room_mask,
                dist=dist,
                sure_rooms=sure_rooms,
                markers=markers,
                polygons_named=polygons_named,
                offset_x=offset_x,
                offset_y=offset_y,
            )
        return str(output_csv_path)

    # With a template CSV: generate analytics and fill template coordinates instead.
    matched_by_name: Dict[str, Dict[str, Any]] = {}
    for area in matched:
        raw_name = str(area.get("name", "")).strip()
        key = clean_pdf_text(raw_name)
        if not key:
            continue
        matched_by_name[key] = area

    template_names = template_index.keys()
    report = generate_analytics(template_names, matched_by_name)
    print_analytics_summary(report)

    # Save analytics JSON next to the CSV (CLI) or under temp/ (API).
    analytics_path = output_csv_path.with_name("analytics.json")
    save_analytics(report, analytics_path)

    filled_rows = fill_template_coordinates(
        template_rows=template_rows,
        matched_areas_by_name=matched_by_name,
        dpi=300,
    )

    write_csv_from_template(template_header, filled_rows, output_csv_path)

    if save_debug_images:
        _save_debug_images(
            output_dir=output_dir,
            image_clean_bgr=image_clean_bgr,
            image_named_bgr=image_named_bgr,
            green_mask_clean=green_mask_clean,
            room_mask=room_mask,
            dist=dist,
            sure_rooms=sure_rooms,
            markers=markers,
            polygons_named=polygons_named,
            offset_x=offset_x,
            offset_y=offset_y,
        )

    return str(output_csv_path)


def _save_debug_images(
    *,
    output_dir: Path,
    image_clean_bgr: np.ndarray,
    image_named_bgr: np.ndarray,
    green_mask_clean: np.ndarray,
    room_mask: np.ndarray,
    dist: np.ndarray,
    sure_rooms: np.ndarray,
    markers: np.ndarray,
    polygons_named: list[list[tuple[int, int]]],
    offset_x: int,
    offset_y: int,
) -> None:
    """Optional debug image export, mirroring the original CLI script behavior."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Alignment debug rectangle
    h_clean, w_clean = image_clean_bgr.shape[:2]
    alignment_debug = image_named_bgr.copy()
    top_left = (offset_x, offset_y)
    bottom_right = (offset_x + w_clean, offset_y + h_clean)
    cv2.rectangle(alignment_debug, top_left, bottom_right, (0, 0, 255), 3)
    cv2.imwrite(str(output_dir / "alignment_debug.png"), alignment_debug)

    # Visualize polygons in named space
    vis_image_named = image_named_bgr.copy()
    for poly in polygons_named:
        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis_image_named, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

    cv2.imwrite(str(output_dir / "named_first_page.png"), image_named_bgr)
    cv2.imwrite(str(output_dir / "clean_first_page.png"), image_clean_bgr)
    cv2.imwrite(str(output_dir / "green_mask_clean.png"), green_mask_clean)
    cv2.imwrite(str(output_dir / "room_mask.png"), room_mask)

    if dist.size and float(dist.max()) > 0:
        dist_vis = (dist / float(dist.max()) * 255.0).astype(np.uint8)
    else:
        dist_vis = np.zeros_like(room_mask, dtype=np.uint8)
    cv2.imwrite(str(output_dir / "dist.png"), dist_vis)
    cv2.imwrite(str(output_dir / "sure_rooms.png"), sure_rooms)

    markers_vis = np.zeros_like(image_clean_bgr)
    uniq = np.unique(markers)
    for m in uniq:
        if m <= 1:
            continue
        color = (
            int((37 * int(m)) % 255),
            int((17 * int(m)) % 255),
            int((97 * int(m)) % 255),
        )
        markers_vis[markers == m] = color
    cv2.imwrite(str(output_dir / "markers.png"), markers_vis)
    cv2.imwrite(str(output_dir / "detected_polygons_named.png"), vis_image_named)

