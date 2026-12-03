from __future__ import annotations
from dataclasses import dataclass, field
import math
import cv2
import networkx as nx
import numpy as np
from skimage.morphology import skeletonize

@dataclass
class Edge:
    points: np.ndarray
    start_tip: bool = False
    end_tip: bool = False
    component: int = 0
    role: str = "secondary"
    width_factor: float = 1.0

@dataclass
class Scene:
    edges: list[Edge]
    topology: str
    target_components: int
    frame: str
    border_sides: tuple[str, ...] = ()
    diagnostics: dict = field(default_factory=dict)

def pixel_graph(skeleton):
    sk = skeletonize(np.asarray(skeleton) > 0)
    pixels = set(map(tuple, np.column_stack(np.nonzero(sk))))
    graph = nx.Graph()
    graph.add_nodes_from(pixels)
    for y, x in pixels:
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            q = (y+dy, x+dx)
            if q not in pixels: continue


            if dy and dx and ((y+dy, x) in pixels or (y, x+dx) in pixels): continue
            graph.add_edge((y, x), q, weight=math.hypot(dy, dx))
    return graph

def trace_edges(graph):
    special = {p for p, degree in graph.degree if degree != 2}
    visited = set()
    paths = []
    def walk(a, b):
        path = [a, b]; visited.add(frozenset((a, b)))
        while path[-1] not in special:
            options = [q for q in graph[path[-1]] if q != path[-2]]
            if len(options) != 1: break
            q = options[0]
            key = frozenset((path[-1], q))
            if key in visited: break
            visited.add(key); path.append(q)
            if q == path[0]: break
        return path
    for p in sorted(special) + sorted(set(graph)-special):
        for q in sorted(graph[p]):
            if frozenset((p, q)) not in visited: paths.append(walk(p, q))
    return paths

def prune_spurs(graph, max_length=3.0):
    graph = graph.copy()
    for _ in range(2):
        remove = set()
        for path in trace_edges(graph):
            if len(path) < 2: continue
            length = sum(graph[a][b]["weight"] for a,b in zip(path[:-1], path[1:]))
            if length >= max_length: continue
            if graph.degree(path[0]) == 1 and graph.degree(path[-1]) >= 3: remove.update(path[:-1])
            elif graph.degree(path[-1]) == 1 and graph.degree(path[0]) >= 3: remove.update(path[1:])
        if not remove: break
        graph.remove_nodes_from(remove)
    return graph

def graph_nodes(graph, radius=3.):
    candidates = {p for p,d in graph.degree if d >= 3}


    unions=nx.utils.UnionFind(candidates)
    routes={}
    for p in sorted(candidates):
        distance,paths=nx.single_source_dijkstra(graph,p,cutoff=radius,weight="weight")
        for q in candidates.intersection(distance):
            unions.union(p,q);routes[(p,q)]=paths[q]
    clusters=[]
    for group in unions.to_sets():
        region=set(group)
        for (p,q),path in routes.items():
            if p in group and q in group:region.update(path)
        clusters.append(region)
    degrees = []
    for cluster in clusters:


        outside = {q for p in cluster for q in graph[p] if q not in cluster}
        degrees.append(len(list(nx.connected_components(graph.subgraph(outside)))))
    return clusters, degrees

def resample(points, step=1.0):
    points = np.asarray(points, float)
    if len(points) < 2: return points
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-7]
    points = points[keep]
    if len(points) < 2: return points
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    positions = np.linspace(0, arc[-1], max(2, int(math.ceil(arc[-1]/step))+1))
    return np.column_stack([np.interp(positions, arc, points[:,d]) for d in (0,1)])

def normals(points):
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    return np.column_stack([-tangent[:,1], tangent[:,0]])

def scene_from_hand(skeleton):
    sk = np.asarray(skeleton)
    if sk.shape != (256,256): raise ValueError("hand skeleton must be 256 x 256")
    graph = pixel_graph(sk)
    if not graph: raise ValueError("hand skeleton is empty")
    labels = {p:i for i, group in enumerate(nx.connected_components(graph)) for p in group}
    edges = []
    for path in trace_edges(graph):
        if len(path) < 2: continue
        points = np.asarray(path, float)[:,::-1]


        start_tip=graph.degree(path[0])==1;end_tip=graph.degree(path[-1])==1
        if start_tip and any(v in (0,255) for v in path[0]):
            vector=points[1]-points[0];vector/=max(np.linalg.norm(vector),1e-8)
            points=np.vstack([points[0]-vector*35,points]);start_tip=False
        if end_tip and any(v in (0,255) for v in path[-1]):
            vector=points[-1]-points[-2];vector/=max(np.linalg.norm(vector),1e-8)
            points=np.vstack([points,points[-1]+vector*35]);end_tip=False
        edges.append(Edge(points,start_tip,end_tip,labels[path[0]]))
    if not edges: raise ValueError("draw a line rather than isolated points")
    return Scene(edges, "hand", nx.number_connected_components(graph), "defined_by_hand",
                 diagnostics={"source_cycles": nx.cycle_basis(graph).__len__()})

def curvy_line(a,b,rng,bend=.1,masonry=False,material='concrete',width=4.,max_offset_px=None):

    from .paths import segmented_line
    return segmented_line(a,b,rng,bend,masonry,material,width,max_offset_px)

def length(points):
    return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
