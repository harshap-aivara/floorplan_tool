from typing import Any

import cv2
import numpy as np


def extract_green_mask(image: np.ndarray) -> np.ndarray:
    """
    Extract a binary mask of green pixels from a BGR image.

    Parameters
    ----------
    image : numpy.ndarray
        Input image in BGR color space (as used by OpenCV).

    Returns
    -------
    numpy.ndarray
        Single-channel binary mask (uint8) where green pixels are 255
        and non-green pixels are 0.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Green range tuned for typical CAD / architectural drawings.
    lower_green = np.array([35, 40, 40], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Step 1: reconnect small wall gaps (closing) and slightly thicken walls (dilation)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Step 2: remove small noise components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 300:
            mask[labels == i] = 0

    return mask


def order_points_rectangle(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Order 4-point polygon vertices as a rectangle:

        top-left, top-right, bottom-right, bottom-left
    """
    if len(points) != 4:
        return points

    pts = np.array(points, dtype="float32")  # shape (4, 2)

    # s = x + y
    s = pts.sum(axis=1)
    # diff = x - y
    diff = np.diff(pts, axis=1).reshape(-1)

    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(diff)]
    bottom_left = pts[np.argmax(diff)]

    ordered = np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")

    return [(int(x), int(y)) for x, y in ordered]


def sort_vertices_clockwise(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Sort polygon vertices clockwise for consistent export/drawing.
    Uses centroid angle ordering and rotates so the first point is the top-left
    (smallest x+y) for stability.
    """
    if len(points) < 3:
        return points

    pts = np.array(points, dtype=np.float32)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))

    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    order = np.argsort(angles)  # CCW
    ordered = pts[order]

    # Convert to clockwise by reversing (keep first element stable via rotation below)
    ordered = ordered[::-1]

    ordered_list: list[tuple[int, int]] = [(int(x), int(y)) for x, y in ordered]
    # Rotate so smallest (x+y) is first (top-left-ish)
    start_idx = min(range(len(ordered_list)), key=lambda i: ordered_list[i][0] + ordered_list[i][1])
    return ordered_list[start_idx:] + ordered_list[:start_idx]


def build_room_interior_mask(wall_mask: np.ndarray) -> np.ndarray:
    """
    Build a mask of enclosed interior regions (rooms/corridors) from a wall mask.

    Steps:
    - Invert wall mask to get free space
    - Flood fill from the image border to identify outside free space
    - Remove outside region, leaving enclosed interior regions only
    """
    if wall_mask.ndim != 2:
        raise ValueError("wall_mask must be single-channel")

    free = cv2.bitwise_not(wall_mask)
    free[wall_mask > 0] = 0  # keep as in the requested spec

    h, w = free.shape[:2]
    ff = free.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    # Flood-fill the *outside* free-space from a border seed and paint it to 0,
    # leaving only enclosed interior free-space as 255.
    cv2.floodFill(ff, flood_mask, seedPoint=(0, 0), newVal=0)
    return ff


def distance_transform_seeds(room_mask: np.ndarray, thresh_ratio: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute distance transform on the room interior mask and threshold it to get
    sure-room seeds for watershed.

    Returns:
      dist (float32), sure_rooms (uint8, 0/255)
    """
    if room_mask.ndim != 2:
        raise ValueError("room_mask must be single-channel")

    # Fill tiny holes in interiors so distance peaks form reliably.
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(room_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Compute distance transform once (fast), then apply a per-component relative
    # threshold so small rooms still get seeds (global max would starve them).
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)

    num, comp, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8), connectivity=8)
    sure_rooms = np.zeros_like(cleaned, dtype=np.uint8)

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 500:
            continue
        region = comp == i
        maxv = float(dist[region].max()) if region.any() else 0.0
        if maxv <= 0:
            continue
        sure_rooms[region & (dist >= (thresh_ratio * maxv))] = 255

    return dist, sure_rooms


def watershed_markers(
    image_bgr: np.ndarray,
    wall_mask: np.ndarray,
    room_mask: np.ndarray,
    sure_rooms: np.ndarray,
) -> np.ndarray:
    """
    Run watershed segmentation to split merged interior regions into separate markers.

    Returns:
      markers (int32): -1 are boundaries, 1 is background, 2..N are regions
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a BGR image (H,W,3)")

    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(room_mask, kernel, iterations=2)
    unknown = cv2.subtract(sure_bg, sure_rooms)

    _, markers = cv2.connectedComponents((sure_rooms > 0).astype(np.uint8))
    markers = markers + 1
    markers[unknown > 0] = 0
    markers[wall_mask > 0] = 0

    markers = cv2.watershed(image_bgr, markers.astype(np.int32))
    return markers


def polygons_from_markers(
    markers: np.ndarray,
    min_area: float = 500.0,
    epsilon_ratio: float = 0.003,
) -> list[list[tuple[int, int]]]:
    """
    Extract one polygon per watershed marker label (> 1).
    """
    if markers.ndim != 2:
        raise ValueError("markers must be 2D")

    polygons: list[list[tuple[int, int]]] = []
    labels = np.unique(markers)

    for lab in labels:
        if lab <= 1:
            continue

        region_mask = (markers == lab).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Use largest contour for this region
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        # Reject corridor-like long/thin regions
        x, y, w, h = cv2.boundingRect(contour)
        if w > 0 and h > 0:
            if (w / h) > 6.0 or (h / w) > 6.0:
                continue

        perim = cv2.arcLength(contour, True)
        if perim <= 0:
            continue

        approx = cv2.approxPolyDP(contour, epsilon_ratio * perim, True)
        if len(approx) < 4 or len(approx) > 15:
            continue

        poly: list[tuple[int, int]] = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
        poly = sort_vertices_clockwise(poly)
        polygons.append(poly)

    return polygons


def detect_polygons(mask: np.ndarray, min_area: float = 500.0) -> list[list[tuple[int, int]]]:
    """
    Detect polygonal contours from a binary mask.

    Parameters
    ----------
    mask : numpy.ndarray
        Single-channel binary mask (uint8), e.g. output of extract_green_mask.
    min_area : float, optional
        Minimum contour area in pixels to keep.

    Returns
    -------
    list[list[tuple[int, int]]]
        List of polygons, where each polygon is a list of (x, y) coordinates.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    polygons: list[list[tuple[int, int]]] = []

    for idx, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        # Prefer leaf contours (no children) to capture interior rooms.
        if hierarchy is not None:
            child = hierarchy[0][idx][2]
            if child != -1:
                continue

        epsilon = 0.005 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Filter polygons by vertex count to reduce noise (borders, shafts, etc.)
        vertex_count = len(approx)
        if vertex_count < 4 or vertex_count > 15:
            continue

        poly: list[tuple[int, int]] = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]

        # Enforce consistent winding / ordering for stable export
        poly = sort_vertices_clockwise(poly)

        # Only enforce strict rectangle ordering for 4-vertex polygons (after winding)
        if len(poly) == 4:
            poly = order_points_rectangle(poly)
        polygons.append(poly)

    return polygons


