import math
from typing import Any, Dict, List

import cv2
import numpy as np


def match_labels_to_polygons(
    polygons: List[List[tuple[int, int]]],
    labels: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Assign each label to the polygon that contains it (point-in-polygon), or
    to the nearest polygon by centroid distance if no polygon contains the label.

    Parameters
    ----------
    polygons : list of list of (x, y)
        Each polygon is 4 corners: TL, TR, BR, BL.
    labels : list of dict
        Each has keys 'text', 'x', 'y'.

    Returns
    -------
    list of dict
        Each has 'name' (str) and 'coordinates' (list of (x,y)).
    """
    if not polygons or not labels:
        return []

    # Precompute centroids for fallback
    centroids: List[tuple[float, float]] = []
    for poly in polygons:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        centroids.append((sum(xs) / len(xs), sum(ys) / len(ys)))

    results: List[Dict[str, Any]] = []

    for label in labels:
        name = label["text"]
        lx, ly = label["x"], label["y"]
        label_pt = (float(lx), float(ly))

        matched = False
        for i, poly in enumerate(polygons):
            contour = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            if cv2.pointPolygonTest(contour, label_pt, False) >= 0:
                results.append({"name": name, "coordinates": list(poly)})
                matched = True
                break

        if not matched:
            best_idx = 0
            best_dist = math.sqrt((lx - centroids[0][0]) ** 2 + (ly - centroids[0][1]) ** 2)
            for i in range(1, len(centroids)):
                d = math.sqrt((lx - centroids[i][0]) ** 2 + (ly - centroids[i][1]) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            results.append({"name": name, "coordinates": list(polygons[best_idx])})

    # Sort by vertical position (top to bottom) using polygon centroid y
    for area in results:
        coords = area["coordinates"]
        cy = sum(p[1] for p in coords) / len(coords)
        area["centroid_y"] = cy
    results.sort(key=lambda a: a["centroid_y"])
    for area in results:
        del area["centroid_y"]

    return results
