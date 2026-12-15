import shapely as sh
from Rhino.Geometry import Point3d, Polyline, Line
from shapely.geometry import  Point, LinearRing, LineString, Polygon, MultiPolygon, GeometryCollection, LineString, MultiLineString



def rhino_to_shapely(rhino_polyline, normalize=False, precision=None):
    points = list(rhino_polyline)
    # Convert Rhino Point3d to Shapely-compatible 2D points (x, y)
    shapely_points = [(pt.X, pt.Y) for pt in points]

    # Create a Shapely Polygon
    shapely_poly = Polygon(shapely_points)
    
    if normalize:
        shapely_poly = shapely_poly.normalize()
    if precision is not None:
        shapely_poly = sh.set_precision(shapely_poly, precision)
        
    return shapely_poly


def shapely_to_rhino(shp_geom, *, maintain_z=False):
    """
    Convert a Shapely Polygon / LinearRing / LineString to a Rhino Polyline.
    """
    # choose the coordinate sequence
    # if isinstance(shp_geom, Polygon):
    #     coords = shp_geom.exterior.coords
    # elif isinstance(shp_geom, (LinearRing, LineString)):
    #     coords = shp_geom.coords
    # else:
    #     raise TypeError("Expected Polygon, LinearRing or LineString.")

    # build Rhino points
    coords = shp_geom.exterior.coords
    if maintain_z:
        pts = [Point3d(*c) if len(c) == 3 else Point3d(c[0], c[1], 0) for c in coords]
    else:
        pts = [Point3d(c[0], c[1], 0) for c in coords]

    return Polyline(pts)



def rhino_to_shapely_linestring(rhino_line, normalize=False, precision=None):
    # Handles Rhino.Geometry.Line or Rhino.Geometry.LineCurve

    try:
        # Line: extract start and end
        start = rhino_line.From
        end = rhino_line.To
        coords = [(start.X, start.Y), (end.X, end.Y)]
    except AttributeError:
        # LineCurve or PolylineCurve: sample all points
        try:
            points = rhino_line.ToNurbsCurve().Points
            coords = [(pt.Location.X, pt.Location.Y) for pt in points]
        except:
            raise ValueError("Unsupported Rhino object. Provide Line or convertible Curve.")

    shapely_line = LineString(coords)

    if normalize:
        shapely_line = shapely_line.normalize()
    if precision is not None:
        shapely_line = sh.set_precision(shapely_line, precision)

    return shapely_line



def shapely_to_rhino_linestring(shapely_line):
    coords = list(shapely_line.coords)

    if len(coords) == 2:
        # Simple Line
        pt1 = Point3d(coords[0][0], coords[0][1], 0)
        pt2 = Point3d(coords[1][0], coords[1][1], 0)
        return Line(pt1, pt2)
    elif len(coords) > 2:
        # Polyline
        pts = [Point3d(x, y, 0) for x, y in coords]
        return Polyline(pts)
    else:
        raise ValueError("Shapely LineString must have at least 2 coordinates.")


def rhino_to_shapely_point(rhino_point, normalize=False, precision=None):
    """
    Convert a Rhino Point3d to a Shapely Point (ignoring Z).

    Parameters
    ----------
    rhino_point : Rhino.Geometry.Point3d
        Input Rhino point.
    normalize : bool, optional
        If True, normalize the geometry.
    precision : float, optional
        If set, applies geometric precision with shapely.set_precision.

    Returns
    -------
    shapely_point : shapely.geometry.Point
        The 2D Shapely point.
    """
    shapely_point = Point(rhino_point.X, rhino_point.Y)

    if normalize:
        shapely_point = shapely_point.normalize()
    if precision is not None:
        shapely_point = sh.set_precision(shapely_point, precision)

    return shapely_point