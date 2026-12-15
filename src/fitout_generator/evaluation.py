import networkx as nx
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from typology.constant import ZoneType


def _count_notches(polygon: Polygon) -> int:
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


def _frequency_of_vibration(polygon: Polygon) -> float:
    """freq in [0, 1], derived from normalized number of notches."""
    vertices = len(list(polygon.exterior.coords)) - 1
    if vertices < 4:
        return 0.0

    notches = _count_notches(polygon)
    notches_norm = notches / (vertices - 3)

    freq = 16 * (notches_norm - 0.5) ** 4 - 8 * (notches_norm - 0.5) ** 2 + 1
    return float(np.clip(freq, 0.0, 1.0))


def _amplitude_of_vibration(polygon: Polygon) -> float:
    """ampl in [0, 1), relative boundary increase over convex hull."""
    hull = polygon.convex_hull
    per_poly = polygon.length
    per_hull = hull.length

    if per_poly == 0:
        return 0.0

    ampl = (per_poly - per_hull) / per_poly
    return float(np.clip(ampl, 0.0, 1.0))


def _convex_hull_deviation(polygon: Polygon) -> float:
    """conv in [0, 1), area deviation from convex hull."""
    hull = polygon.convex_hull
    area_hull = hull.area
    area_poly = polygon.area

    if area_hull == 0:
        return 0.0

    conv = (area_hull - area_poly) / area_hull
    return float(np.clip(conv, 0.0, 1.0))


def _polygon_complexity(polygon: Polygon) -> dict:
    """Return components and final complexity."""
    freq = _frequency_of_vibration(polygon)
    ampl = _amplitude_of_vibration(polygon)
    conv = _convex_hull_deviation(polygon)

    compl = 0.8 * (ampl * freq) + 0.2 * conv

    return {
        "freq": freq,
        "ampl": ampl,
        "conv": conv,
        "complexity": float(np.clip(compl, 0.0, 1.0)),
    }


def _polygon_from_geom(geom):
    if geom is None:
        return None
    if isinstance(geom, Polygon):
        return geom
    if not isinstance(geom, (list, tuple)):
        return None
    polys = [g for g in geom if isinstance(g, Polygon) and not g.is_empty]
    if not polys:
        return None
    buffered = [g.buffer(0.01) for g in polys]
    merged = unary_union(buffered)
    if merged.is_empty:
        return None
    shrunk = merged.buffer(-0.01)
    if shrunk.is_empty:
        return None
    if isinstance(shrunk, Polygon):
        return shrunk
    if getattr(shrunk, "geom_type", "") == "MultiPolygon":
        parts = list(shrunk.geoms)
        if not parts:
            return None
        return max(parts, key=lambda g: g.area)
    return None

# -----------------------------------------------------------------------------
#  Metric
# -----------------------------------------------------------------------------
# valid only when in creates one connected component
def is_connected(G_fp):
    return get_n_components(G_fp) == 1

def get_central_node(G_fp):
    largest_access_node = None
    largest_access_area = 0
    for u, d in G_fp.nodes(data=True):
        # print(u)
        # for k, v in d.items():
            # print(k, v)
        if d['cell_type'] == ZoneType.CIRCULATION:
            if largest_access_area < d['area']:
                largest_access_node = u
                largest_access_area = d['area']
    return largest_access_node

def get_eccentricity(G_fp):
    # find the central access node
    central_node = get_central_node(G_fp)
    if is_connected(G_fp):
        return nx.eccentricity(G_fp, central_node)
    else:
        return 1e10 # large number for disconnected components
    

def get_avg_distance(G_fp):
    # find the central access node
    central_node = get_central_node(G_fp)
    if is_connected(G_fp):
        # Get shortest path lengths from v to all other nodes
        lengths = nx.single_source_shortest_path_length(G_fp, central_node)

        # Drop self-distance
        lengths_no_self = [dist for u, dist in lengths.items() if u != central_node]

        # Compute average distance from v to all others
        avg_distance = sum(lengths_no_self) / len(lengths_no_self)
        return avg_distance
    else:
        return 1e10 # large number for disconnected components


def get_n_components(G_fp):
    return nx.number_connected_components(G_fp)

def get_n_terminal_spaces(G_fp):
    rooms = [u for u, d in G_fp.nodes(data='cell_type') if d!=ZoneType.CIRCULATION]
    terminal_rooms = [room for room in rooms if G_fp.degree[room] == 1]
    return len(terminal_rooms)

    
def get_n_spaces(G_fp):
    rooms = [u for u, d in G_fp.nodes(data='cell_type') if d!=ZoneType.CIRCULATION]
    return len(rooms)


def get_n_cycles(G_fp):
    num_cycle = len(nx.cycle_basis(G_fp))
    return num_cycle
   
    
def get_weighted_compactness(G_fp):
    areas = []
    perimeters = []
    for u, d in G_fp.nodes(data=True):
        areas.append(d['area'])
        perimeter = sum([l.length for l in d['boundary_segment']])
        perimeters.append(perimeter)
    total_area = sum(areas)
    weighted_compactness = sum([a/total_area*(4*np.pi*a/p**2) for a, p in zip(areas, perimeters)])
    return weighted_compactness


def get_program_fitness_mae(G_fp, area_ratio):
    zone_list = list(ZoneType)

    zone_area = {k: 0.0 for k in zone_list}
    total = 0.0

    for u, d in G_fp.nodes(data=True):
        zone_area[d['cell_type']] += d['area']
        total += d['area']

    # Allow area_ratio keys to be either ZoneType or string names.
    def _as_zone(z):
        return z if isinstance(z, ZoneType) else ZoneType[str(z)]

    ratio_by_zone = {_as_zone(k): float(v) for k, v in area_ratio.items()}

    # Convert to ratios
    zone_list_defined = zone_list[1:]
    actual_ratio = {z: (zone_area[z] / total) for z in zone_list_defined}
    per_zone_abs_err = {z: abs(actual_ratio[z] - ratio_by_zone[z]) for z in zone_list_defined}
    mae = sum(per_zone_abs_err.values()) / len(per_zone_abs_err)
    return mae


def get_weighted_polygon_complexity(G_fp):
    areas = []
    complexities = []
    for _, data in G_fp.nodes(data=True):
        poly = _polygon_from_geom(data.get("geom"))
        if poly is None:
            continue
        comps = _polygon_complexity(poly)
        areas.append(poly.area)
        complexities.append(comps["complexity"])
    total_area = sum(areas)
    if total_area <= 0:
        return 0.0
    weighted = sum(c * a for c, a in zip(complexities, areas)) / total_area
    return weighted
    
    
def hamming_partition_change(x1, x2):
    """Count bit flips between x1 and x2. Works when x1/x2 are 0/1 arrays."""
    x1 = np.asarray(x1).astype(np.int8)
    x2 = np.asarray(x2).astype(np.int8)
    if x1.shape != x2.shape:
        raise ValueError("x1 and x2 must have the same shape")
    return int(np.sum(x1 ^ x2))  # XOR then sum
