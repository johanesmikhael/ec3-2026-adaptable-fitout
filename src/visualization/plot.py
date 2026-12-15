import numpy as np
import networkx as nx

import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_hex

from typology.constant import COLORS_ZONE, COLORS_ACCESS, COLORS_ADJ
from typology.constant import ZoneType, AccessType

import shapely as sh

def create_plot(figsize=(8,8), dpi=150):
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    return fig, ax


def plot_polygon(ax, poly, **kwargs):
    """
    Plotting a polygon into matplotlib ax
    """
    path = Path.make_compound_path(
        Path(np.asarray(poly.exterior.coords)[:, :2]),
        *[Path(np.asarray(ring.coords)[:, :2]) for ring in poly.interiors])

    patch = PathPatch(path, **kwargs)
    collection = PatchCollection([patch], **kwargs)
    
    ax.add_collection(collection, autolim=True)
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.axis('off')
    return ax



def plot_floorplan_graph(ax, G_fp, color='access'):
    pos = {}
    areas =[]
    node_colors = []
    mult = 10
    for n, d in G_fp.nodes(data=True):
        pos[n] = d['pos']
        areas.append(d['area']*mult)
        node_colors.append(COLORS_ZONE[d['cell_type'].value])
    
    edge_colors = []
    for u, v, d in G_fp.edges(data=True):
        if color == 'adj':
            edge_colors.append(COLORS_ADJ[d['type'].value])
        else:
            edge_colors.append(COLORS_ACCESS[d['type'].value]) #  access type is default scheme



    nx.draw_networkx_nodes(G_fp, pos=pos, node_size=areas, node_color=node_colors, ax=ax)
    nx.draw_networkx_edges(G_fp, pos=pos, width=1.0, edge_color=edge_colors, ax=ax)

    return ax



def plot_floor_area(ax, G_fp):
    # geoms = []
    # colors = []
    buffer_dist = 0.05
    for n, d in G_fp.nodes(data=True):
        color = COLORS_ZONE[d['cell_type'].value]
        cell_geoms = [sh.buffer(p, buffer_dist, cap_style='round', join_style='mitre') for p in d['geom']]
        cell_geoms = sh.unary_union(cell_geoms)
        cell_geoms = sh.buffer(cell_geoms, -buffer_dist, cap_style='round', join_style='mitre')
        plot_polygon(ax, cell_geoms, facecolor=color, alpha=0.1, edgecolor='gray',linestyle='--')

