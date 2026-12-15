from pydantic import BaseModel, field_serializer, field_validator, model_validator
from pydantic_core import core_schema
from typology.constant import ZoneType, AccessType, BoundaryType
from enum import Enum
from typing import Any, List, Set, Tuple, Literal
from copy import deepcopy

from geom.utils import shared_edge_v2, get_bounding_box, get_aspect_ratio
from shapely import unary_union

class Meta(BaseModel):
    units: str = "m"


class NodeBase(BaseModel):
    id: int
    zone: ZoneType

    # Accept enum names (case-insensitive) or numeric values
    @field_validator("zone", mode="before")
    @classmethod
    def zone_from_name_or_value(cls, v: Any):
        if isinstance(v, ZoneType):
            return v
        if isinstance(v, str):
            try:
                return ZoneType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid ZoneType name: {v}")
        if isinstance(v, int):
            return ZoneType(v)
        raise ValueError(f"Invalid ZoneType: {v!r}")

    # Emit enum NAME in JSON
    @field_serializer("zone", when_used="json")
    def zone_to_name(self, v: ZoneType) -> str:
        return v.name

class BBox(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float

class Node(NodeBase):
    centroid: Tuple[float, float]
    area: float
    perim_total: float
    perim_windows: float
    perim_walls: float
    perim_doors: float
    perim_partitions: float
    perim_open: float
    bbox: BBox
    aspect_ratio: float
    graph_degree: int
    adjacency_ids: List[int]



class EdgeBase(BaseModel):
    u: int
    v: int
    access: AccessType

    # Accept enum names (case-insensitive) or numeric values
    @field_validator("access", mode="before")
    @classmethod
    def zone_from_name_or_value(cls, v: Any):
        if isinstance(v, AccessType):
            return v
        if isinstance(v, str):
            try:
                return AccessType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid AccessType name: {v}")
        if isinstance(v, int):
            return AccessType(v)
        raise ValueError(f"Invalid AccessType: {v!r}")

    # Emit enum NAME in JSON
    @field_serializer("access", when_used="json")
    def zone_to_name(self, v: AccessType) -> str:
        return v.name


class Edge(EdgeBase):
    width_m: float


class Stats(BaseModel):
    entrances: List[int] = []
    total_area: float


class FloorplanGraphBase(BaseModel):
    nodes: List[NodeBase]
    edges: List[EdgeBase]

    @model_validator(mode="after")
    def validate_references(self) -> "FloorplanGraphBase":
        # unique node ids
        ids = [n.id for n in self.nodes]
        id_set: Set[int] = set(ids)
        if len(ids) != len(id_set):
            dupes = {i for i in ids if ids.count(i) > 1}
            raise ValueError(f"Duplicate node ids found: {sorted(dupes)}")

        # edges must reference existing nodes
        missing_pairs: List[Tuple[int, int]] = []
        missing_nodes: Set[int] = set()
        for e in self.edges:
            if e.u not in id_set:
                missing_nodes.add(e.u)
            if e.v not in id_set:
                missing_nodes.add(e.v)
            if e.u not in id_set or e.v not in id_set:
                missing_pairs.append((e.u, e.v))
        if missing_nodes:
            raise ValueError(
                f"Edges reference unknown node ids {sorted(missing_nodes)}; "
                f"offending edges: {missing_pairs}"
            )

        # (optional) forbid exact duplicate undirected edges
        seen: Set[Tuple[int, int, str]] = set()
        dups: List[Tuple[int, int, str]] = []
        for e in self.edges:
            # normalize as undirected; include access type so different types can coexist
            key = (min(e.u, e.v), max(e.u, e.v), e.access.name)
            if key in seen:
                dups.append((e.u, e.v, e.access.name))
            else:
                seen.add(key)
        if dups:
            raise ValueError(f"Duplicate edges found (u,v,access): {dups}")


        return self

class FloorplanGraph(BaseModel):
    meta: Meta
    nodes: List[Node]
    edges: List[Edge]
    stats: Stats

    @model_validator(mode="after")
    def validate_references(self) -> "FloorplanGraph":
        # unique node ids
        ids = [n.id for n in self.nodes]
        id_set: Set[int] = set(ids)
        if len(ids) != len(id_set):
            dupes = {i for i in ids if ids.count(i) > 1}
            raise ValueError(f"Duplicate node ids found: {sorted(dupes)}")

        # edges must reference existing nodes
        missing_pairs: List[Tuple[int, int]] = []
        missing_nodes: Set[int] = set()
        for e in self.edges:
            if e.u not in id_set:
                missing_nodes.add(e.u)
            if e.v not in id_set:
                missing_nodes.add(e.v)
            if e.u not in id_set or e.v not in id_set:
                missing_pairs.append((e.u, e.v))
        if missing_nodes:
            raise ValueError(
                f"Edges reference unknown node ids {sorted(missing_nodes)}; "
                f"offending edges: {missing_pairs}"
            )

        # (optional) forbid exact duplicate undirected edges
        seen: Set[Tuple[int, int, str]] = set()
        dups: List[Tuple[int, int, str]] = []
        for e in self.edges:
            # normalize as undirected; include access type so different types can coexist
            key = (min(e.u, e.v), max(e.u, e.v), e.access.name)
            if key in seen:
                dups.append((e.u, e.v, e.access.name))
            else:
                seen.add(key)
        if dups:
            raise ValueError(f"Duplicate edges found (u,v,access): {dups}")

        # stats.entrances must be valid ids
        bad_entrances = [i for i in self.stats.entrances if i not in id_set]
        if bad_entrances:
            raise ValueError(f"stats.entrances references unknown ids: {bad_entrances}")

        return self
    

def fp_graph_to_pydantic(G_fp):
    total_area = 0.0

    nodes = []

    # mark initial circulation area (lobby) as entrances
    entrances = [u for u, d in G_fp.nodes(data='cell_type') if d == ZoneType.CIRCULATION]

    for u, d in G_fp.nodes(data=True):
        # print(d['cell_type'])
        area = d['area']
        total_area += area
        node_id = u
        zone = d['cell_type']
        cx, cy = d['pos']
        perim_total = 0.0
        perim_windows = 0.0
        perim_walls = 0.0
        perim_partitions = 0.0
        perim_doors = 0.0
        perim_open = 0.0
        for btype, bsegment in zip(d['boundary_type'], d['boundary_segment']):
            length = bsegment.length
            perim_total += length
            if btype == BoundaryType.EMPTY:
                perim_open += length
            elif btype == BoundaryType.WALL:
                perim_walls += length
            elif btype == BoundaryType.WINDOW:
                perim_windows += length
            elif btype == BoundaryType.DOOR:
                perim_doors += length
            elif btype == BoundaryType.PARTITION:
                perim_partitions += length
            else:
                raise NotImplementedError(f"Boundary type {btype} not supported")
            
        # geometry
        floor_polygons = d['geom']
        min_x, min_y, max_x, max_y = get_bounding_box(floor_polygons)
        bbox = BBox(xmin=round(min_x, 1), 
                    ymin=round(min_y, 1),
                    xmax=round(max_x, 1), 
                    ymax=round(max_y, 1))
        floor_polygon = unary_union(floor_polygons)
        aspect_ratio = get_aspect_ratio(floor_polygon)
        graph_degree = G_fp.degree(u)
        adjacency_ids = list(G_fp.neighbors(u))
        
        nodes.append(Node(id=node_id,
                            zone=zone,
                            centroid=(round(cx, 1), round(cy, 1)),
                            area=round(area, 1),
                            perim_total=round(perim_total, 1),
                            perim_windows=round(perim_windows, 1),
                            perim_doors=round(perim_doors, 1),
                            perim_walls=round(perim_walls, 1),
                            perim_partitions=round(perim_partitions, 1),
                            perim_open=round(perim_open, 1),
                            bbox= bbox,
                            aspect_ratio= round(aspect_ratio,1),
                            graph_degree= graph_degree,
                            adjacency_ids=adjacency_ids))


    edges = []

    for u, v, d in G_fp.edges(data=True):
        access = d['type']
        width_m = d['width_m']
        # weight = round(d['weight'], 1)
        u_polygon = unary_union(G_fp.nodes[u]['geom']).normalize()
        v_polygon = unary_union(G_fp.nodes[v]['geom']).normalize()
        # print(u, v)
        # print(type(u_polygon))
        # print(type(v_polygon))
        edges.append(Edge(u=u,
                        v=v,
                        access=access,
                        width_m=round(width_m, 1)))

    meta = Meta()
    stats = Stats(entrances=entrances,
                total_area=round(total_area))


    fp_graph = FloorplanGraph(meta=meta,
                            nodes=nodes,
                            edges=edges,
                            stats=stats)
    
    return fp_graph



def schema_for_ollama_strings(base_schema):
    s = deepcopy(base_schema)

    def names(e):
        return [m.name for m in e if m.name != "UNDEFINED"]

    s["$defs"]["ZoneType"] = {
        "title": "ZoneType",
        "type": "string",
        "enum": names(ZoneType),
    }
    s["$defs"]["AccessType"] = {
        "title": "AccessType",
        "type": "string",
        "enum": names(AccessType),
    }
    return s


class ZoneBase(BaseModel):
    zone: ZoneType

    # Accept enum names (case-insensitive) or numeric values
    @field_validator("zone", mode="before")
    @classmethod
    def zone_from_name_or_value(cls, v: Any):
        if isinstance(v, ZoneType):
            return v
        if isinstance(v, str):
            try:
                return ZoneType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid ZoneType name: {v}")
        if isinstance(v, int):
            return ZoneType(v)
        raise ValueError(f"Invalid ZoneType: {v!r}")

    # Emit enum NAME in JSON
    @field_serializer("zone", when_used="json")
    def zone_to_name(self, v: ZoneType) -> str:
        return v.name
    

class AccessBase(BaseModel):
    access: AccessType

    # Accept enum names (case-insensitive) or numeric values
    @field_validator("access", mode="before")
    @classmethod
    def zone_from_name_or_value(cls, v: Any):
        if isinstance(v, AccessType):
            return v
        if isinstance(v, str):
            try:
                return AccessType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid AccessType name: {v}")
        if isinstance(v, int):
            return AccessType(v)
        raise ValueError(f"Invalid AccessType: {v!r}")

    # Emit enum NAME in JSON
    @field_serializer("access", when_used="json")
    def zone_to_name(self, v: AccessType) -> str:
        return v.name
    

def safe_val(x):
    """Convert Pydantic/Enum/dict/object attributes into plain strings or numbers."""
    if isinstance(x, Enum):
        return x.name  # or x.value, depending on your Enum
    return x if x is not None else ""

def pydantic_to_llm_tables(data):
    # extract node attributes whether dict or object
    def get_val(n, k):
        if isinstance(n, dict):
            return safe_val(n.get(k, ""))
        return safe_val(getattr(n, k, ""))

    keys = ["id","zone","cx","cy","area","perim_total","perim_windows",
            "perim_walls","perim_doors","perim_partitions","perim_empty"]

    nodes = sorted(data.nodes, key=lambda n: get_val(n, "id"))

    # markdown table
    header = "| " + " | ".join(keys) + " |"
    sep = "| " + " | ".join("---" for _ in keys) + " |"
    body = ["| " + " | ".join(str(get_val(n, k)) for k in keys) + " |" for n in nodes]
    node_table = "\n".join([header, sep, *body])

    # COO edges
    def edge_val(e, k):
        if isinstance(e, dict):
            return safe_val(e.get(k))
        return safe_val(getattr(e, k, None))

    seen = set()
    lines = []
    for e in data.edges:
        u, v = int(edge_val(e, "u")), int(edge_val(e, "v"))
        a, b = (u, v) if u <= v else (v, u)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        comment = f" # access={edge_val(e,'access')}, weight={edge_val(e,'weight')}"
        lines.append(f"({a}, {b}){comment}")
    coo = "Edge list (COO):\n" + "\n".join(lines)

    return node_table, coo



# for openai schema
class FloorNode(BaseModel):
    id: int
    zone: Literal[
        ZoneType.SERVICE,
        ZoneType.CIRCULATION,
        ZoneType.WORK,
        ZoneType.MEETING,
        ZoneType.SUPPORT,
    ]

    # Accept enum names (case-insensitive) or numeric values
    @field_validator("zone", mode="before")
    @classmethod
    def zone_from_name_or_value(cls, v: Any):
        if isinstance(v, ZoneType):
            return v
        if isinstance(v, str):
            try:
                return ZoneType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid ZoneType name: {v}")
        if isinstance(v, int):
            return ZoneType(v)
        raise ValueError(f"Invalid ZoneType: {v!r}")

    # Emit enum NAME in JSON
    @field_serializer("zone", when_used="json")
    def zone_to_name(self, v: ZoneType) -> str:
        return v.name
    


class AccessNode(BaseModel):
    u: int
    v: int
    access: Literal[
        AccessType.OPEN,
        AccessType.DOOR,
        AccessType.WINDOW,
    ]
    @field_validator("access", mode="before")
    @classmethod
    def zone_from_name_or_value(cls, v: Any):
        if isinstance(v, AccessType):
            return v
        if isinstance(v, str):
            try:
                return AccessType[v.upper()]
            except KeyError:
                raise ValueError(f"Invalid AccessType name: {v}")
        if isinstance(v, int):
            return AccessType(v)
        raise ValueError(f"Invalid AccessType: {v!r}")

    # Emit enum NAME in JSON
    @field_serializer("access", when_used="json")
    def zone_to_name(self, v: AccessType) -> str:
        return v.name
    

class FloorplanGraphBaseDefined(BaseModel):
    nodes: List[FloorNode]
    edges: List[AccessNode]

    @model_validator(mode="after")
    def validate_references(self) -> "FloorplanGraphBaseDefined":
        # unique node ids
        ids = [n.id for n in self.nodes]
        id_set: Set[int] = set(ids)
        if len(ids) != len(id_set):
            dupes = {i for i in ids if ids.count(i) > 1}
            raise ValueError(f"Duplicate node ids found: {sorted(dupes)}")

        # edges must reference existing nodes
        missing_pairs: List[Tuple[int, int]] = []
        missing_nodes: Set[int] = set()
        for e in self.edges:
            if e.u not in id_set:
                missing_nodes.add(e.u)
            if e.v not in id_set:
                missing_nodes.add(e.v)
            if e.u not in id_set or e.v not in id_set:
                missing_pairs.append((e.u, e.v))
        if missing_nodes:
            raise ValueError(
                f"Edges reference unknown node ids {sorted(missing_nodes)}; "
                f"offending edges: {missing_pairs}"
            )

        # (optional) forbid exact duplicate undirected edges
        seen: Set[Tuple[int, int, str]] = set()
        dups: List[Tuple[int, int, str]] = []
        for e in self.edges:
            # normalize as undirected; include access type so different types can coexist
            key = (min(e.u, e.v), max(e.u, e.v), e.access.name)
            if key in seen:
                dups.append((e.u, e.v, e.access.name))
            else:
                seen.add(key)
        if dups:
            raise ValueError(f"Duplicate edges found (u,v,access): {dups}")


        return self