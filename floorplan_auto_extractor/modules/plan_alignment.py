from typing import List, Tuple

import cv2
import numpy as np


def compute_translation_offset(
    image_named_bgr: np.ndarray,
    image_clean_bgr: np.ndarray,
) -> tuple[int, int]:
    """
    Compute the (x, y) translation offset that places the clean, cropped
    floorplan image inside the full-sheet named image using template matching.
    """
    gray_named = cv2.cvtColor(image_named_bgr, cv2.COLOR_BGR2GRAY)
    gray_clean = cv2.cvtColor(image_clean_bgr, cv2.COLOR_BGR2GRAY)

    # Remove right-side title block from the named sheet to avoid false matches.
    h_named, w_named = gray_named.shape
    effective_width = int(w_named * 0.80)
    gray_named_cropped = gray_named[:, :effective_width]

    # If the clean template is larger than the cropped region (can happen if the
    # crop is too aggressive), fall back to using the full named image.
    h_clean, w_clean = gray_clean.shape
    if h_clean > gray_named_cropped.shape[0] or w_clean > gray_named_cropped.shape[1]:
        gray_named_cropped = gray_named

    # Use the clean image as template inside the (possibly cropped) named image.
    result = cv2.matchTemplate(gray_named_cropped, gray_clean, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    if max_val < 0.6:
        raise RuntimeError(f"Floorplan alignment failed: low template score ({max_val:.3f})")

    offset_x, offset_y = max_loc
    return offset_x, offset_y


def translate_polygons(
    polygons_clean: List[List[Tuple[int, int]]],
    offset_x: int,
    offset_y: int,
    width_named: int,
    height_named: int,
) -> List[List[Tuple[int, int]]]:
    """
    Translate polygons from clean-image coordinates into named-image coordinates
    using a simple (offset_x, offset_y) shift, clipping to image bounds.
    """
    translated: List[List[Tuple[int, int]]] = []

    for poly in polygons_clean:
        new_poly: List[Tuple[int, int]] = []

        for x, y in poly:
            xn = x + offset_x
            yn = y + offset_y

            if 0 <= xn < width_named and 0 <= yn < height_named:
                new_poly.append((xn, yn))

        if len(new_poly) >= 3:
            translated.append(new_poly)

    return translated

