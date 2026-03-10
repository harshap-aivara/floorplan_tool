from typing import List, Tuple

import cv2
import numpy as np


def compute_homography_clean_to_named(
    image_named_bgr: np.ndarray,
    image_clean_bgr: np.ndarray,
    max_features: int = 5000,
    ratio_thresh: float = 0.75,
) -> np.ndarray:
    """
    Compute a homography that maps coordinates from the clean (cropped) image
    into the named image coordinate space using ORB feature matching.
    """
    gray_named = cv2.cvtColor(image_named_bgr, cv2.COLOR_BGR2GRAY)
    gray_clean = cv2.cvtColor(image_clean_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(max_features)

    kp_named, des_named = orb.detectAndCompute(gray_named, None)
    kp_clean, des_clean = orb.detectAndCompute(gray_clean, None)

    if des_named is None or des_clean is None:
        raise RuntimeError("ORB could not find descriptors in one of the images.")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(des_named, des_clean, k=2)

    good_matches = []
    for m_n in raw_matches:
        if len(m_n) != 2:
            continue
        m, n = m_n
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)

    if len(good_matches) < 10:
        raise RuntimeError(f"Not enough good ORB matches for homography: {len(good_matches)}")

    src_pts = np.float32([kp_clean[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_named[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        raise RuntimeError("cv2.findHomography failed to compute a valid matrix.")

    return H


def transform_polygons(
    polygons: List[List[Tuple[int, int]]],
    H: np.ndarray,
    target_width: int,
    target_height: int,
    min_area: float = 200.0,
) -> List[List[Tuple[int, int]]]:
    """
    Apply a homography to a list of polygons and filter out degenerate ones.

    Coordinates are clipped to image bounds and polygons with tiny areas are
    discarded to keep only meaningful room shapes.
    """
    if H is None:
        raise ValueError("Homography matrix H must not be None.")

    transformed: List[List[Tuple[int, int]]] = []

    for poly in polygons:
        if len(poly) < 3:
            continue

        pts = np.float32(poly).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(pts, H)

        warped = warped.reshape(-1, 2)
        warped_int: List[Tuple[int, int]] = []
        for x_f, y_f in warped:
            x = int(round(x_f))
            y = int(round(y_f))

            if x < 0 or y < 0 or x >= target_width or y >= target_height:
                continue

            warped_int.append((x, y))

        if len(warped_int) < 3:
            continue

        contour = np.array(warped_int, dtype=np.int32).reshape(-1, 1, 2)
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        transformed.append(warped_int)

    return transformed

