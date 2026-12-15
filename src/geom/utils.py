# from Rhino.Geometry import Point3d, Polyline, Line
import shapely as sh
from shapely import STRtree
from shapely.geometry import  Point, LinearRing, LineString, Polygon, MultiPolygon, GeometryCollection, LineString, MultiLineString
import shapely.geometry as sg
import shapely.wkt as shapewkt
from shapely import oriented_envelope, distance, unary_union, difference
from shapely.ops import nearest_points, split
import numpy as np
from shapely.ops import linemerge, snap
from shapely.affinity import scale

from itertools import combinations

from shapely import to_wkb, from_wkb





np.seterrcall(None)           # no write−method required
np.seterr(all='ignore')       # never trigger the callback

np.set_printoptions(formatter={'float': '{:.5f}'.format})


class Settings:
    PRECISION = 0.001



def is_polygon_exterior_ccw(polygon):
    ring = LinearRing(polygon.exterior.coords)
    return sh.is_ccw(ring)



def get_bounding_box(polygons):
    """
    Get bounding box from collection of polygons
    """
    polys = []
    for p in polygons:
        if isinstance(p, str):
            p = shapewkt.loads(p)
        assert isinstance(p, Polygon)
        polys.append(p)
    geom_collection = GeometryCollection(polys)
    min_x, min_y, max_x, max_y = geom_collection.bounds
    return min_x, min_y, max_x, max_y


def boolean_differences(geom, bs):
    """
    Returning the remaining of geom that doesnt intersect with bs geometries
    """
    assert isinstance(geom, Polygon)
    for b in bs:
        assert isinstance(b, Polygon)
        geom = difference(geom, b)
    if isinstance(geom, MultiPolygon):
        return geom.geoms
    if isinstance(geom, GeometryCollection):
        geoms = [g for g in geom.geoms if isinstance(g, Polygon)]
        return geoms
    else:
        return [geom]
    


def get_aspect_ratio(polygon):
    """
    Get aspect ratio of a geometry from its oriented bbox
    """
    if isinstance(polygon, str):
        polygon = shapewkt.loads(polygon)
    assert isinstance(polygon, Polygon)
    assert polygon.is_valid

    obb = oriented_envelope(polygon)
    pts = list(obb.exterior.coords)
    pt0 = pts[0] # origin
    ptx = pts[1] # side a
    pty = pts[-2] # side b
    min_dist = min(distance(Point(pt0), Point(ptx)), distance(Point(pt0), Point(pty)))
    max_dist = max(distance(Point(pt0), Point(ptx)), distance(Point(pt0), Point(pty)))

    if min_dist == 0:
        raise Exception('degenerate wall geometry found, thickness==0')
    

    return min_dist/max_dist

def get_length(polygon):
    """
    Get aspect ratio of a geometry from its oriented bbox
    """
    if isinstance(polygon, str):
        polygon = shapewkt.loads(polygon)
    assert isinstance(polygon, Polygon)
    assert polygon.is_valid

    obb = oriented_envelope(polygon)
    pts = list(obb.exterior.coords)
    pt0 = pts[0] # origin
    ptx = pts[1] # side a
    pty = pts[-2] # side b
    max_dist = max(distance(Point(pt0), Point(ptx)), distance(Point(pt0), Point(pty)))

    if max_dist == 0:
        raise Exception('degenerate wall geometry found, thickness==0')
    
    return max_dist


def boundary_segments(polygon):
    """Return a list of LineString segments for the polygon's exterior (and interiors, if any)."""
    # assert isinstance(polygon, Polygon)
    assert polygon.is_valid
    segs = []
    # exterior ring
    coords = list(polygon.exterior.coords)
    segs += [LineString([coords[i], coords[i+1]])
             for i in range(len(coords)-1)]
    return segs


def longest_segment(ls):
    """Return the longest segment of a LineString."""
    c = list(ls.coords)
    return max(
        (LineString([c[i], c[i+1]]) for i in range(len(c)-1)),
        key=lambda s: s.length
    )

def longest_edge_length(polygon):
    # Extract exterior coords as an (N×2) array
    coords = np.asarray(polygon.exterior.coords)
    # Edge‐vectors between consecutive points
    deltas = coords[1:] - coords[:-1]
    # Euclidean lengths of each segment
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    # Return the maximum length as a Python float
    return float(lengths.max())



def remove_constrictions(poly: Polygon, d: float) -> Polygon:
    # 1) Erode by d: this will pinch off all passages narrower than 2*d
    eroded = poly.buffer(-d,
                         quad_segs=16,
                         join_style=2,   # 1=round, 2=mitre, 3=bevel
                         cap_style=1)    # only matters if poly is open
    # 2) Dilate by d: restore the bulk of the shape
    reopened = eroded.buffer(+d,
                             quad_segs=16,
                             join_style=2,
                             cap_style=1)
    # buffer can return a MultiPolygon if pieces disconnect;
    # union them back together if you really want a single polygon
    return unary_union(reopened)


def shared_edge(p1, p2):
    """Return the shared edge as a LineString or None."""
    b = p1.boundary.intersection(p2.boundary)
    if b.is_empty:
        return None
    m = linemerge(b)
    if isinstance(m, LineString):
        return m
    if isinstance(m, MultiLineString):
        return max(m, key=lambda s: s.length)
    return None



def shared_edge_v2(p1, p2):
    """Return the shared edge as a LineString or MultiLineString."""
    eps = 0.02
    p1 = p1.buffer(eps, cap_style=1)
    p2 = p2.buffer(eps, cap_style=1)
    b = p1.boundary.intersection(p2.boundary, grid_size=Settings.PRECISION)
    print(b)
    if b.is_empty:
        return None
    if isinstance(b, LineString):
        return b
    m = linemerge(b)
    if isinstance(m, LineString):
        return m
    if isinstance(m, MultiLineString):
        return m
    return None


def get_shared_edge_idx(u, v):
    # print('find_intersection')
    u_segments = [l.buffer(0.02, cap_style=2) for l in boundary_segments(u)]
    v_segments = [l.buffer(0.02, cap_style=2) for l in boundary_segments(v)]
    v_segments_tree = STRtree(v_segments)
    u_itx = set()
    v_itx = set()
    for i, u_segment in enumerate(u_segments):
        v_idx = v_segments_tree.query(u_segment, predicate='intersects')
        u_area = u_segment.area
        if len(v_idx) > 0:
            for v_id in v_idx:
                v_segment = v_segments[v_id]
                inter = u_segment.intersection(v_segment)
                if isinstance(inter, Polygon) and not inter.is_empty:
                    v_area = v_segment.area
                    if min(u_area, v_area)*0.5 < inter.area: #meaningful intersection
                        u_itx.add(i)
                        v_itx.add(v_id.item())
    return tuple(u_itx), tuple(v_itx)

def merge_segments(segments):
    assert len(segments) > 0
    tol = 0.01
    if len(segments) > 1:
        merged = linemerge(segments)
        return merged
    else:
        return segments[0]

def get_shortest_shared_edge(u, v, shared_idx):
    u_idx = shared_idx[0]
    v_idx = shared_idx[1]
    u_segments = boundary_segments(u)
    u_segments = [u_segments[i] for i in u_idx]
    v_segments = boundary_segments(v)
    v_segments = [v_segments[i] for i in v_idx]
    u_length = sum([l.length for l in u_segments])
    v_length = sum([l.length for l in v_segments])
    if u_length < v_length:
        return merge_segments(u_segments)
    else:
        return merge_segments(v_segments)

                

def all_nested(lst):
    return all(isinstance(i, list) for i in lst)








