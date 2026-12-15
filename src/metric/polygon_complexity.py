from __future__ import annotations

from typing import Dict

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


def count_notches(polygon: Polygon) -> int:
    """Count concave vertices (notches) for a simple polygon without holes."""
    poly = orient(polygon, sign=1.0)
    coords = list(poly.exterior.coords)[:-1]

    n = len(coords)
    if n < 4:
        return 0

    notches = 0
    for i in range(n):
        p_prev = np.array(coords[(i - 1) % n])
        p_curr = np.array(coords[i])
        p_next = np.array(coords[(i + 1) % n])

        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        cross = np.cross(v1, v2)
        if cross < 0:
            notches += 1

    return notches


def frequency_of_vibration(polygon: Polygon) -> float:
    """freq in [0, 1], derived from normalized number of notches."""
    vertices = len(list(polygon.exterior.coords)) - 1
    if vertices < 4:
        return 0.0

    notches = count_notches(polygon)
    notches_norm = notches / (vertices - 3)

    freq = 16 * (notches_norm - 0.5) ** 4 - 8 * (notches_norm - 0.5) ** 2 + 1
    return float(np.clip(freq, 0.0, 1.0))


def amplitude_of_vibration(polygon: Polygon) -> float:
    """ampl in [0, 1), relative boundary increase over convex hull."""
    hull = polygon.convex_hull
    per_poly = polygon.length
    per_hull = hull.length

    if per_poly == 0:
        return 0.0

    ampl = (per_poly - per_hull) / per_poly
    return float(np.clip(ampl, 0.0, 1.0))


def convex_hull_deviation(polygon: Polygon) -> float:
    """conv in [0, 1), area deviation from convex hull."""
    hull = polygon.convex_hull
    area_hull = hull.area
    area_poly = polygon.area

    if area_hull == 0:
        return 0.0

    conv = (area_hull - area_poly) / area_hull
    return float(np.clip(conv, 0.0, 1.0))


def polygon_complexity(polygon: Polygon) -> Dict[str, float]:
    """Return components and final complexity."""
    freq = frequency_of_vibration(polygon)
    ampl = amplitude_of_vibration(polygon)
    conv = convex_hull_deviation(polygon)

    compl = 0.8 * (ampl * freq) + 0.2 * conv

    return {
        "freq": freq,
        "ampl": ampl,
        "conv": conv,
        "complexity": float(np.clip(compl, 0.0, 1.0)),
    }
