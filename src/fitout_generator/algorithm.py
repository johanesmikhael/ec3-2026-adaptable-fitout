import numpy as np
import networkx as nx
import shapely as sh
from shapely import from_wkb, STRtree, unary_union
from shapely.geometry import LineString, MultiPolygon, Polygon, LinearRing, Point
from typing import List, Tuple, Dict, Set, Optional, Sequence, Iterable
from collections import Counter
from itertools import product

from geom.utils import (
    get_aspect_ratio,
    get_length,
    longest_edge_length,
    boolean_differences,
    shared_edge,
    get_shared_edge_idx,
    get_shortest_shared_edge,
    remove_constrictions,
    longest_segment,
    boundary_segments,
    Settings,
)

from fitout_generator.evaluation import(
    get_eccentricity,
    get_n_components,
    get_n_terminal_spaces,
    get_n_cycles,
    get_weighted_compactness,
    get_n_spaces,
    is_connected
)

from fitout_generator.llm import(
    get_program_ratio_prompt,
    infer_ollama
)

from geom.graph import get_convex_subgraphs, get_coarsened_graph, get_visgraph_from_nodes


from typology.constant import Preference

from typology.constant import BoundaryType, PolygonType, AdjacencyType, ZoneType, AccessType

from typology.constant import space_classification

from visualization.plot import create_plot, plot_polygon, plot_floorplan_graph, plot_floor_area



from copy import deepcopy

import json
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Geometry
# -----------------------------------------------------------------------------


def load_geometry(json_path):
    with open(json_path, 'r') as f:
        geom_data = json.load(f)
    
    for k, v in geom_data.items():
        v = [sh.set_precision(from_wkb(s), Settings.PRECISION) for s in v]
        geom_data[k] = v
    return geom_data


def subtract_obstacles_from_floors(
    sh_floors: List[Polygon],
    geom_trees: dict,
    min_area: float,
    slenderness_thresh: float = 0.5,
    small_area_thresh: float = 0.2,
    ) -> Tuple[List[Polygon], List[Polygon]]:
    """Boolean subtract structures, windows, and doors from floors, split by size and slenderness.
    Returns
    -------
    poly_floor : list of kept floor polygons
    poly_small : list of small/slender parts to be optionally merged later
    """
    poly_floor: List[Polygon] = []
    poly_small: List[Polygon] = []

    struct_tree = geom_trees['structure']
    window_tree = geom_trees['windows']
    door_tree = geom_trees['doors']


    for f in sh_floors:
        ix_struct = struct_tree.query(f, predicate="intersects")
        ix_window = window_tree.query(f, predicate="intersects")
        ix_door = door_tree.query(f, predicate="intersects")


        struct_geoms = struct_tree.geometries.take(ix_struct)
        window_geoms = window_tree.geometries.take(ix_window)
        door_geoms = door_tree.geometries.take(ix_door)
        geoms = np.concatenate([struct_geoms, window_geoms, door_geoms])
        subtracted_floors = boolean_differences(f, geoms)
        for s in subtracted_floors:
            if s.area > small_area_thresh: # remove very tiny parts
                if s.area <= min_area:
                    # test slenderness
                    if get_aspect_ratio(s) > slenderness_thresh:
                        poly_floor.append(s)
                    else:
                        poly_small.append(s)
                else:
                    poly_floor.append(s)
    return poly_floor, poly_small


def merge_small_parts(
    poly_floor: List[Polygon],
    poly_small: List[Polygon],
    precision: float,
    join_offset: float = 0.02,
    min_shared_len: float = 0.1,
    ) -> List[Polygon]:
    """Attach small parts to nearby floor polygons by longest shared interface."""
    if not poly_small:
        return list(poly_floor)

    floor_tree = STRtree(poly_floor)
    to_join_dict = {}

    for enum, p in enumerate(poly_small):
        p_offset = p.buffer(join_offset)
        ix_adj = floor_tree.query(p_offset)
        if len(ix_adj) > 0:
            max_edge = 0.0
            max_idx = None
            for ix in ix_adj:
                f_poly = floor_tree.geometries.take(ix)
                inter = p_offset.intersection(f_poly)
                if isinstance(inter, Polygon) and not inter.is_empty:
                    L = longest_edge_length(inter)
                    if L > min_shared_len:
                        if L > max_edge:
                            max_idx = ix
                            max_edge = L
                        elif L == max_edge:
                            prev_poly = poly_floor[max_idx]
                            new_poly = poly_floor[ix]
                            #smaller area wins
                            if new_poly.area < prev_poly.area:
                                max_idx = ix
            if max_idx is not None:
                key = max_idx.item()
                to_join = to_join_dict.get(key, [])
                to_join.append(enum)
                to_join_dict[key] = to_join


    merged= []

    # Merge groups
    for floor_idx, small_idxs in to_join_dict.items():
        base = poly_floor[floor_idx]
        to_add = [poly_small[i] for i in small_idxs]
        merged_poly = unary_union([base, *to_add], grid_size=precision)
        merged.append(merged_poly)
    


    # Add any remaining base floors that had no attachments
    for i, base in enumerate(poly_floor):
        if i not in to_join_dict:
            merged.append(base)

    return merged


def clean_constrictions(polys: List[Polygon], *, throat_width: float = 0.1) -> List[Polygon]:
    """Remove small constrictions from each polygon."""
    return [remove_constrictions(m, throat_width) for m in polys]


def classify_boundaries(
    geom_trees: dict,
    seg_offset: float = 0.05,
    ) -> Tuple[List[List[BoundaryType]], List[List[LineString]]]:
    """For each polygon, label each boundary segment by adjacency type."""
    struct_tree = geom_trees['structure']
    window_tree = geom_trees['windows']
    door_tree = geom_trees['doors']
    floor_tree = geom_trees['floors']
    sh_floor_cleaned = floor_tree.geometries

    boundary_list: List[List[BoundaryType]] = []
    segment_list: List[List[LineString]] = []

    for enum, geom in enumerate(sh_floor_cleaned):
        segments = boundary_segments(geom)
        boundary_types: List[BoundaryType] = []

        for seg in segments:
            buf = seg.buffer(seg_offset)
            idx_floor = floor_tree.query(buf)
            idx_wall = struct_tree.query(buf)
            idx_window = window_tree.query(buf)
            idx_door = door_tree.query(buf)

            best = (0.0, BoundaryType.EMPTY)
            for ix in idx_floor:
                if ix != enum:
                    inter = buf.intersection(sh_floor_cleaned[ix])
                    if isinstance(inter, Polygon) and not inter.is_empty:
                        L = longest_edge_length(inter)
                        if L > best[0]:
                            best = (L, BoundaryType.EMPTY)

            for ix in idx_wall:
                inter = buf.intersection(struct_tree.geometries.take(ix))
                if isinstance(inter, Polygon) and not inter.is_empty:
                    L = longest_edge_length(inter)
                    if L > best[0]:
                        best = (L, BoundaryType.WALL)

            for ix in idx_window:
                inter = buf.intersection(window_tree.geometries.take(ix))
                if isinstance(inter, Polygon) and not inter.is_empty:
                    L = longest_edge_length(inter)
                    if L > best[0]:
                        best = (L, BoundaryType.WINDOW)

            for ix in idx_door:
                inter = buf.intersection(door_tree.geometries.take(ix))
                if isinstance(inter, Polygon) and not inter.is_empty:
                    L = longest_edge_length(inter)
                    if L > best[0]:
                        best = (L, BoundaryType.DOOR)

            boundary_types.append(best[1])

        assert len(segments) == len(boundary_types)
        boundary_list.append(boundary_types)
        segment_list.append(segments)

    return boundary_list, segment_list


# -----------------------------------------------------------------------------
# Graph construction
# -----------------------------------------------------------------------------

def get_cell_type(floor_poly, geom_data):
    service_pts = geom_data['service_markers']
    circulation_pts = geom_data['circulation_markers']
    for pt in service_pts:
        if floor_poly.contains(pt):
            return ZoneType.SERVICE
    for pt in circulation_pts:
        if floor_poly.contains(pt):
            return ZoneType.CIRCULATION
    return ZoneType.UNDEFINED


def build_graph(
    geom_data:dict,
    geom_trees:dict,
    boundary_list: List[List[BoundaryType]],
    ) -> nx.Graph:

    window_tree = geom_trees['windows']
    door_tree = geom_trees['doors']
    floor_tree = geom_trees['floors']
    sh_floor_cleaned = floor_tree.geometries
    sh_windows = window_tree.geometries
    sh_doors = door_tree.geometries

    
    G = nx.Graph()
    # Floors as nodes
    for i, u in enumerate(sh_floor_cleaned):
        area = u.area
        ar = float(get_aspect_ratio(u))
        c = u.centroid
        node_id = f"floor-{i}"
        cell_type = get_cell_type(u, geom_data)
        G.add_node(
            node_id,
            area=area,
            ar=ar,
            geom=u,
            pos=(c.x, c.y),
            type=PolygonType.FLOOR,
            cell_type=cell_type,
            boundary_type=boundary_list[i],
        )

    # Doors / windows as nodes
    for i, u in enumerate(sh_doors):
        area = u.area
        length = float(get_length(u))
        c = u.centroid
        node_id = f"door-{i}"
        G.add_node(node_id, area=area, length=length, geom=u, pos=(c.x, c.y), type=PolygonType.DOOR)

    for i, u in enumerate(sh_windows):
        area = u.area
        length = float(get_length(u))
        c = u.centroid
        node_id = f"window-{i}"
        G.add_node(node_id, area=area, length=length, geom=u, pos=(c.x, c.y), type=PolygonType.WINDOW)


    # Edges
    for i, u in enumerate(sh_floor_cleaned):
        u_id = f"floor-{i}"
        u_offset = u.buffer(0.05)

        # Floor-floor open adjacencies
        ix_adj = floor_tree.query(u_offset)
        for ix in ix_adj:
            j = int(ix.item())
            if i == j:
                continue
            v_id = f"floor-{j}"
            if G.has_edge(u_id, v_id):
                continue
            v = sh_floor_cleaned[j]
            inter = u_offset.intersection(v)
            if isinstance(inter, Polygon) and not inter.is_empty:
                L = longest_edge_length(inter)
                if L > 0.5:
                    shared_idx = get_shared_edge_idx(u, v)
                    shared_edge_dict = {u_id: shared_idx[0], v_id: shared_idx[1]}
                    geom = get_shortest_shared_edge(u, v, shared_idx)
                    u_pos, v_pos = G.nodes[u_id]["pos"], G.nodes[v_id]["pos"]
                    distance = float(np.linalg.norm((u_pos[0] - v_pos[0], u_pos[1] - v_pos[1])))
                    G.add_edge(
                        u_id,
                        v_id,
                        geom=geom,
                        length=L,
                        type=AdjacencyType.OPEN,
                        distance=distance,
                        shared_edge_dict=shared_edge_dict,
                    )

        
        if door_tree:
            idx_door = door_tree.query(u_offset)
            for ix in idx_door:
                j = int(ix.item())
                v_id = f"door-{j}"
                inter = u_offset.intersection(sh_doors[j])
                if isinstance(inter, Polygon) and not inter.is_empty:
                    L = longest_edge_length(inter)
                    if L > 0.5:
                        u_pos, v_pos = G.nodes[u_id]["pos"], G.nodes[v_id]["pos"]
                        distance = float(np.linalg.norm((u_pos[0] - v_pos[0], u_pos[1] - v_pos[1])))
                        G.add_edge(u_id, v_id, length=L, type=AdjacencyType.DOOR, distance=distance)


        if window_tree:
            idx_window = window_tree.query(u_offset)
            for ix in idx_window:
                j = int(ix.item())
                v_id = f"window-{j}"
                inter = u_offset.intersection(sh_windows[j])
                if isinstance(inter, Polygon) and not inter.is_empty:
                    L = longest_edge_length(inter)
                    if L > 0.5:
                        u_pos, v_pos = G.nodes[u_id]["pos"], G.nodes[v_id]["pos"]
                        distance = float(np.linalg.norm((u_pos[0] - v_pos[0], u_pos[1] - v_pos[1])))
                        G.add_edge(u_id, v_id, length=L, type=AdjacencyType.WINDOW, distance=distance)

    return G


def create_adjacency_graph(
    G: nx.Graph
    ):
    G_adj = G.copy()
    windows = []
    doors = []
    for u, d in G_adj.nodes(data=True):
        if d['type'] == PolygonType.DOOR:
            doors.append(u)
        if d['type'] == PolygonType.WINDOW:
            windows.append(u)


    for door in doors:
        l = list(G_adj.neighbors(door))
        if len(l) == 2:
            length = G_adj[door][l[0]]['length']
            geom = G.nodes[door]['geom']
            u_pos, v_pos = G.nodes[l[0]]['pos'], G.nodes[l[1]]['pos']
            distance = np.linalg.norm((u_pos[0]-v_pos[0], u_pos[1]-v_pos[1])).item()
            G_adj.add_edge(l[0], l[1], length=length, geom=geom, type=AdjacencyType.DOOR, distance=distance)
    G_adj.remove_nodes_from(doors)

    for window in windows:
        l = list(G_adj.neighbors(window))
        if len(l) == 2:
            length = G_adj[window][l[0]]['length']
            geom = G.nodes[window]['geom']
            u_pos, v_pos = G.nodes[l[0]]['pos'], G.nodes[l[1]]['pos']
            distance = np.linalg.norm((u_pos[0]-v_pos[0], u_pos[1]-v_pos[1])).item()
            G_adj.add_edge(l[0], l[1], length=length, geom=geom, type=AdjacencyType.WINDOW, distance=distance)
    G_adj.remove_nodes_from(windows)


    open_edges = [
        (u, v)
        for u, v, attrs in G_adj.edges(data=True)
        if attrs.get('type') == AdjacencyType.OPEN
        and G_adj.nodes[u].get('cell_type') == ZoneType.UNDEFINED
        and G_adj.nodes[v].get('cell_type') == ZoneType.UNDEFINED
    ]

    return G_adj, open_edges


def set_partition(X, G_adj, open_edges):
    G_adj = G_adj.copy()

    for partition, edge in zip(X, open_edges):
        if partition:
            G_adj[edge[0]][edge[1]]['type'] = AdjacencyType.PARTITION
    return G_adj


def get_partition_geom(G_adj):
    geoms = []
    for u, v, attrs in G_adj.edges(data=True):
        if attrs.get('type') == AdjacencyType.PARTITION:
            boundary = attrs.get('geom')
            geoms.append(sh.buffer(boundary, 0.05, cap_style='flat', join_style='mitre'))
    return geoms




# -----------------------------------------------------------------------------
# Building floor plan graph
# -----------------------------------------------------------------------------

def remove_partition_edges(G: nx.Graph) -> Tuple[nx.Graph, List]:
    """Remove edges labeled as PARTITION; return a copy graph and the list of removed partition geometries."""
    G_rem = G.copy()
    to_remove: List[Tuple] = []
    partitions: List = []
    for u, v, d in G_rem.edges(data=True):
        if d.get("type") == AdjacencyType.PARTITION:
            to_remove.append((u, v))
            partitions.append(d.get("geom"))
    if to_remove:
        G_rem.remove_edges_from(to_remove)
    return G_rem, partitions


def unpack_geoms(geom_data) -> Tuple[List, List, List, List]:
    """Convert GH tree to lists and return (walls, doors, windows, floors)."""
    walls = geom_data['structure']
    doors = geom_data['doors']
    windows = geom_data['windows']
    floors = geom_data['floors']
    return walls, doors, windows, floors

def build_visibility_graph(
    G_rem: nx.Graph,
    walls: Sequence,
    doors: Sequence,
    partitions: Sequence,
    *,
    vis_dist: float = 10.0,
    precision: float = Settings.PRECISION,
):
    """Build visibility graph using provided solids (walls + doors + partitions)."""
    solids = [*walls, *doors, *partitions]
    H = get_visgraph_from_nodes(G_rem, solids, vis_dist=vis_dist, precision=precision)
    return H

def compute_convex_nodegroups(
    H: nx.Graph,
    method: str = "louvain",
    fallback: str = "spectral",
    seed: Optional[int] = None,
    ) -> List[Set]:
    """Compute convex subgraphs; return list of node-sets."""
    subgraphs = get_convex_subgraphs(H, method=method, fallback=fallback, seed=seed)
    # Normalize to node-sets
    groups: List[Set] = []
    for s in subgraphs:
        if isinstance(s, nx.Graph):
            groups.append(set(s.nodes()))
        else:
            groups.append(set(s))
    return groups


def filter_out_service_and_circulation(
    groups: List[Set],
    G_ref: nx.Graph,
    ) -> Tuple[List[Set], List[str], List[str]]:
    """Remove nodes of SERVICE and CIRCULATION from each group.

    Returns cleaned groups and the collected service/entrance node lists.
    """
    services: List[str] = []
    entrances: List[str] = []

    cleaned: List[Set] = []
    for group in groups:
        grp = set(group)
        to_remove = set()
        for n in grp:
            ct = G_ref.nodes[n].get("cell_type")
            if ct == ZoneType.SERVICE:
                to_remove.add(n)
                services.append(n)
            elif ct == ZoneType.CIRCULATION:
                to_remove.add(n)
                entrances.append(n)
        grp -= to_remove
        if len(grp) > 0:
            cleaned.append(grp)
    return cleaned, services, entrances


def split_disconnected_groups(groups: List[Set], G_ref: nx.Graph) -> List[Set]:
    """Ensure each group is connected in G_ref by splitting into connected components."""
    out: List[Set] = []
    for g in groups:
        sub = G_ref.subgraph(g)
        out.extend(list(nx.connected_components(sub)))
    return out


def components_from_node_list(G_ref: nx.Graph, nodes: Iterable[str]) -> List[Set]:
    """Return connected components as node-sets from the subgraph induced by `nodes`."""
    if not nodes:
        return []
    sub = G_ref.subgraph(nodes)
    return list(nx.connected_components(sub))


def add_distance_weights(G: nx.Graph, *, max_dist: float = 10.0) -> nx.Graph:
    """Write a 'weight' attribute on edges based on 1 - (d/max_dist)^2 (clipped to >0)."""
    for u, v, d in G.edges(data=True):
        dist = d.get("distance")
        if dist is None:
            continue
        w = 1.0 - (dist / max_dist) ** 2
        if w < 0:
            w = 0.001
        G[u][v]["weight"] = w
    return G


def coarsen_on_groups(G: nx.Graph, groups: List[Set], *, threshold: float = 0.0) -> nx.Graph:
    """Coarsen graph using provided node groups; then set aggregate attributes."""
    I = get_coarsened_graph(G, groups, threshold=threshold)

    # Aggregate node attributes
    for u, d in I.nodes(data=True):
        areas: List[float] = d.get("area", [])
        total_area = float(sum(areas)) if areas else 0.0
        centroids: List[Tuple[float, float]] = d.get("pos", [])
        if total_area > 0 and centroids:
            weights = [a / total_area for a in areas]
            x = sum(w * c[0] for w, c in zip(weights, centroids))
            y = sum(w * c[1] for w, c in zip(weights, centroids))
        else:
            # Fallback to simple mean if no area present
            if centroids:
                x = sum(c[0] for c in centroids) / len(centroids)
                y = sum(c[1] for c in centroids) / len(centroids)
            else:
                x, y = 0.0, 0.0
        I.nodes[u]["area"] = total_area
        I.nodes[u]["pos"] = (x, y)
        I.nodes[u]["type"] = PolygonType.FLOOR

    # Mark edges as undefined access by default
    for u, v in I.edges():
        I[u][v]["type"] = AccessType.UNDEFINED

    return I

def consolidate_cell_type(G: nx.Graph) -> nx.Graph:
    """If a node's 'cell_type' is a collection, collapse to its most common value."""
    for u, d in G.nodes(data=True):
        ct = d.get("cell_type")
        if isinstance(ct, (list, tuple, set)):
            data = Counter(ct)
            G.nodes[u]["cell_type"] = data.most_common(1)[0][0]
    return G


def process_floor_partitioning(
    G_adj: nx.Graph,
    geom_data:dict,
    seed: Optional[int] = None,
    precision: float = Settings.PRECISION,
    vis_dist: float = Preference.vis_distance,
) -> dict:
    """Run the entire pipeline and return intermediate + final artifacts.

    Returns a dict with keys: H, subgraphs, service_subgraphs, access_subgraphs,
    floors, floor_to_idx, I, G_fp
    """
    # 1) Remove PARTITION edges
    G_rem, partitions = remove_partition_edges(G_adj)

    # 2) Unpack boundary geoms
    walls, doors, windows, floor_geoms = unpack_geoms(geom_data)

    # 3) Build visibility graph
    H = build_visibility_graph(G_rem, walls=walls, doors=doors, partitions=partitions, vis_dist=vis_dist, precision=precision)

    # 4) Convex groups
    groups = compute_convex_nodegroups(H, seed=seed)

    # 5) Drop SERVICE and CIRCULATION, collect them separately
    groups, services, entrances = filter_out_service_and_circulation(groups, G_adj)

    # 6) Ensure connectivity of each group
    groups = split_disconnected_groups(groups, G_adj)

    # 7) Add SERVICE and ENTRANCE components (in H space)
    service_subgraphs = components_from_node_list(H, services)
    access_subgraphs = components_from_node_list(H, entrances)

    groups = list(groups) + service_subgraphs + access_subgraphs

    # 8) Group floor geometries back to GH tree
    # floors_tree, floor_to_idx = group_floor_geometries(groups, floor_geoms)

    # 9) Edge weights on remaining graph
    add_distance_weights(G_rem)

    # 10) Coarsen on groups
    G_fp = coarsen_on_groups(G_rem, groups, threshold=0.0)

    G_fp = consolidate_cell_type(G_fp)

    return G_fp


def enrich_boundary_segment_properties(G_fp, G_adj):
    G_adj = deepcopy(G_adj)
    G_fp = deepcopy(G_fp)

    for u, v, d in G_adj.edges(data=True):
        if d['type'] == AdjacencyType.PARTITION:
            u_b_type = G_adj.nodes[u]['boundary_type']
            v_b_type = G_adj.nodes[v]['boundary_type']
            # change the edge condition from open to partition
            for idx in d['shared_edge_dict'][u]:
                u_b_type[idx] = BoundaryType.PARTITION
            for idx in d['shared_edge_dict'][v]:
                v_b_type[idx] = BoundaryType.PARTITION
            G_adj.nodes[u]['boundary_type'] = u_b_type
            G_adj.nodes[v]['boundary_type'] = v_b_type


    subgraphs = []
    for u, d in G_fp.nodes(data='nodes'):
        subgraphs.append(G_adj.subgraph(d))

    # [print(s.nodes()) for s in subgraphs]

    segments = []
    segments_sh = []
    types = []
    for sub in subgraphs:
        to_remove = {}
        for u, v, d in sub.edges(data=True):
            u_idx = to_remove.get(u,set())
            v_idx = to_remove.get(v,set())
            u_idx.update(d['shared_edge_dict'][u])
            v_idx.update(d['shared_edge_dict'][v])
            to_remove[u] = u_idx
            to_remove[v] = v_idx
        exterior_segments = []
        exterior_types = []
        interior_segments = []
        to_union = []
        for u, d in sub.nodes(data=True):
            geom = d['geom']
            to_union.append(geom)
            boundary = boundary_segments(geom)
            # boundary = d['boundary_segment']
            boundary_type = d['boundary_type']
            for i, (b, t) in enumerate(zip(boundary, boundary_type)):
                if i not in to_remove.get(u, []):
                    exterior_segments.append(b)
                    exterior_types.append(t)
            for item in to_remove.get(u, []):
                # print(u, item)
                # print(boundary_type)
                interior_segments.append(boundary[item])
        # interior_segments = [shapely_to_rhino_linestring(l) for l in interior_segments]
        segments_sh.append(exterior_segments)
        types.append(exterior_types)
        # print(to_union)

    for i, (u, d) in enumerate(G_fp.nodes(data=True)):
        G_fp.nodes[u]['boundary_type'] = types[i]
        G_fp.nodes[u]['boundary_segment'] = segments_sh[i]
    
    return G_fp
  

def total_interface_width(u_nodes, v_nodes, G_adj, allowed_types):
    """Sum 'length' over all adjacencies of allowed types between node sets."""
    total = 0.0
    for a, b in product(u_nodes, v_nodes):
        if not G_adj.has_edge(a, b):
            continue
        data = G_adj.get_edge_data(a, b) or {}
        if data.get('type') in allowed_types:
            total += float(data.get('length', 0.0) or 0.0)
    return total

def decide_access_type(u_nodes, v_nodes, G_adj):
    # collect all adjacency 'type's and count matches
    types = []
    for a, b in product(u_nodes, v_nodes):
        if G_adj.has_edge(a, b):
            t = G_adj.get_edge_data(a, b).get('type')
            if t is not None:
                types.append(t)

    if not types:
        return AccessType.UNDEFINED

    # Rule 1: any OPEN -> OPEN
    if AdjacencyType.OPEN in types:
        return AccessType.OPEN

    # Rule 2: exactly one adjacency -> mirror its type
    if len(types) == 1:
        t = types[0]
        if t == AdjacencyType.DOOR:
            return AccessType.DOOR
        if t == AdjacencyType.WINDOW:
            return AccessType.WINDOW
        return AccessType.UNDEFINED

    # Rule 3: multiple adjacencies, prefer DOOR over WINDOW
    if AdjacencyType.DOOR in types:
        return AccessType.DOOR
    if AdjacencyType.WINDOW in types:
        return AccessType.WINDOW

    return AccessType.UNDEFINED

def enrich_edge_properties(G_fp, G_adj):
    G_fp = deepcopy(G_fp)
    adj_types = [AdjacencyType.DOOR, AdjacencyType.WINDOW, AdjacencyType.OPEN]
    for u, v, d in G_fp.edges(data=True):
        u_nodes = G_fp.nodes[u]['nodes']
        v_nodes = G_fp.nodes[v]['nodes']
        access_type = decide_access_type(u_nodes, v_nodes, G_adj)
        width_m = total_interface_width(u_nodes, v_nodes, G_adj, allowed_types=adj_types)
        G_fp[u][v]['type'] = access_type
        G_fp[u][v]['width_m'] = width_m
    return G_fp
# -----------------------------------------------------------------------------
#  Orchestrator
# -----------------------------------------------------------------------------
def prepare_geometry(filepath='rhino_gh/data/geom.json'):
    geom_data = load_geometry(filepath)
    
    # tree structure
    struct_tree = STRtree(geom_data['structure'])
    window_tree = STRtree(geom_data['windows'])
    door_tree = STRtree(geom_data['doors'])
    geom_trees = {'structure': struct_tree,
                     'windows':window_tree,
                     'doors': door_tree}

    poly_floor, poly_small = subtract_obstacles_from_floors(sh_floors=geom_data['floors'], 
                                                            geom_trees=geom_trees, 
                                                            min_area=Preference.min_area,
                                                            slenderness_thresh=Preference.slenderness_thresh,
                                                            small_area_thresh=Preference.small_area_thresh
                                                            )
    merged_floor = merge_small_parts(poly_floor,
                                     poly_small, 
                                     precision=Settings.PRECISION,
                                     join_offset=Preference.join_offset,
                                     min_shared_len=Preference.min_shared_len)
    
    cleaned_floor = clean_constrictions(merged_floor)

    floor_tree = STRtree(cleaned_floor)
    geom_trees['floors'] = floor_tree

    boundary_list, segment_list = classify_boundaries(geom_trees=geom_trees)
    
    geom_data['floors'] = cleaned_floor
    return geom_data, geom_trees, boundary_list


def main():
    
    geom_data, geom_trees, boundary_list = prepare_geometry()
    # adjacency graph
    G = build_graph(geom_data=geom_data,
                    geom_trees=geom_trees,
                    boundary_list=boundary_list)
    
    
    G_adj, open_edges = create_adjacency_graph(G)


    p = 0.1  # probability of 1
    n = len(open_edges)
    vec = np.random.choice([0, 1], size=n, p=[1-p, p]).astype(np.bool)

    # partitioning
    # print(len(open_edges))

    G_adj = set_partition(vec, G_adj, open_edges)

    
    G_fp = process_floor_partitioning(G_adj,
                                      geom_data=geom_data,
                                      )
    
    G_fp = enrich_boundary_segment_properties(G_fp, G_adj)

    # LLM
    area_ratio = [0.55, 0.2, 0.1, 0.1, 0.05]
    model = 'gemma3:27b'

    prompt_area = get_program_ratio_prompt(G_fp, area_ratio)
    print(prompt_area)
    # G_fp_label = infer_ollama(G_fp, prompt_area, model=model)
    # if G_fp_label is not None:
    #     G_fp = G_fp_label
    # else:
    #     print('infer failed')

    
    eccentricity = get_eccentricity(G_fp)
    n_components = get_n_components(G_fp)
    n_terminal = get_n_terminal_spaces(G_fp)
    n_spaces = get_n_spaces(G_fp)
    n_cycles = get_n_cycles(G_fp)
    compactness = get_weighted_compactness(G_fp)


    print(eccentricity, n_components, n_terminal, n_spaces, n_cycles, compactness)
    
    fig, ax = create_plot()

    for p in geom_data['structure']:
        plot_polygon(ax, p, facecolor='dimgray')

    for p in geom_data['windows']:
        plot_polygon(ax, p, facecolor='skyblue')
    for p in get_partition_geom(G_adj):
        plot_polygon(ax, p, facecolor='lightgray')

    

    plot_floorplan_graph(ax, G_fp)

    plot_floor_area(ax, G_fp)



    fig.savefig('test.png')

    print(is_connected(G_fp))


if __name__  == '__main__':
    main()