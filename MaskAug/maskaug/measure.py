from __future__ import annotations
import math
import cv2
import networkx as nx
import numpy as np
from skimage.morphology import skeletonize
from .geometry import pixel_graph, prune_spurs, graph_nodes, trace_edges, length

PROTOCOL = "maskaug3.geometry.2; foreground=8/background=4; width=2EDT-1px; skeleton=reflected-crop-border"

def label_skeleton(binary,edt):

    if not (binary[0].any() or binary[-1].any() or binary[:,0].any() or binary[:,-1].any()):
        return skeletonize(binary>0)
    padding=min(64,max(8,int(math.ceil(float(edt.max())*2))))
    extended=np.pad(binary,padding,mode='reflect')
    return skeletonize(extended>0)[padding:-padding,padding:-padding]

def measure(mask, detailed=True):
    binary = (np.asarray(mask)>0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary,connectivity=8)
    areas = stats[1:,cv2.CC_STAT_AREA].astype(float)
    sides={}
    for side, values in (("top",labels[0]),("bottom",labels[-1]),("left",labels[:,0]),("right",labels[:,-1])):
        sides[side]=set(int(v) for v in np.unique(values) if v>0)
    touched=[s for s,v in sides.items() if v]
    through_pairs=[]
    keys=list(sides)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            if sides[a]&sides[b]: through_pairs.append([a,b])
    inv=(binary==0).astype(np.uint8)
    nb,bg,bgs,_=cv2.connectedComponentsWithStats(inv,connectivity=4)
    border=set(bg[0])|set(bg[-1])|set(bg[:,0])|set(bg[:,-1])
    holes=[int(bgs[i,cv2.CC_STAT_AREA]) for i in range(1,nb) if i not in border]
    edt=cv2.distanceTransform(binary,cv2.DIST_L2,5)
    sk=label_skeleton(binary,edt)
    width=np.maximum(1,2*edt[sk]-1)


    dominant=1+int(np.argmax(areas)) if len(areas) else 0
    ys,xs=np.nonzero(labels==dominant) if dominant else (np.array([]),np.array([]))
    angle=None; coherence=0.0
    if len(xs)>2:
        points=np.column_stack([xs,ys]).astype(float); points-=points.mean(0)
        eigen,vectors=np.linalg.eigh(points.T@points)
        v=vectors[:,-1]; angle=float(math.degrees(math.atan2(v[1],v[0]))%180)
        coherence=float((eigen[-1]-eigen[0])/max(eigen.sum(),1e-9))
    result={"components":n-1,"foreground_ratio":float(binary.mean()),"foreground_px":int(binary.sum()),
            "width_px":float(np.median(width)) if len(width) else None,
            "width_cv":float(width.std()/max(width.mean(),1e-9)) if len(width) else None,
            "border_sides":touched,"through_pairs":through_pairs,"holes":len(holes),"hole_areas_px":holes,
            "main_angle_deg":angle,"main_coherence":coherence,
            "largest_component_share":float(areas.max()/max(areas.sum(),1)) if len(areas) else 0.,
            "small_components":int(np.sum(areas<3))}
    if not detailed: return result
    graph=prune_spurs(pixel_graph(sk), max_length=max(3.,float(result["width_px"] or 1)*.5))
    clusters,degrees=graph_nodes(graph,max(3.,float(result["width_px"] or 1)*1.8))
    cycles=graph.number_of_edges()-graph.number_of_nodes()+nx.number_connected_components(graph)
    paths=trace_edges(graph)
    angles=[];weights=[]
    for path in paths:
        if len(path)<5: continue
        points=np.asarray(path,float)[:,::-1]
        delta=points[-1]-points[0]
        if np.linalg.norm(delta)<2: continue
        angles.append(math.atan2(delta[1],delta[0]));weights.append(length(points))
    if angles:
        z=np.average(np.exp(2j*np.asarray(angles)),weights=weights)
        fabric_angle=float(np.degrees(np.angle(z))/2%180); fabric_strength=float(abs(z))
    else: fabric_angle=None;fabric_strength=0.
    fragment_angles=[];fragment_areas=[]
    for i in range(1,n):
        y,x=np.nonzero(labels==i)
        if len(x)<3: continue
        pts=np.column_stack([x,y]).astype(float);pts-=pts.mean(0)
        _,v=np.linalg.eigh(pts.T@pts); vec=v[:,-1]
        fragment_angles.append(math.atan2(vec[1],vec[0]));fragment_areas.append(len(x))
    fragment_coherence=float(abs(np.average(np.exp(2j*np.asarray(fragment_angles)),weights=fragment_areas))) if fragment_angles else 0.
    fragment_fabric_angle=float(np.degrees(np.angle(np.average(np.exp(2j*np.asarray(fragment_angles)),weights=fragment_areas)))/2%180) if fragment_angles else None
    sorted_areas=np.sort(areas)
    gini=float((2*np.sum((np.arange(len(areas))+1)*sorted_areas)/(len(areas)*max(areas.sum(),1)))-(len(areas)+1)/len(areas)) if len(areas)>1 else 0.
    result.update(branch_count=sum(d>=3 for d in degrees),intersection_count=sum(d>=4 for d in degrees),
                  endpoints=sum(d==1 for p,d in graph.degree),cycles=int(cycles),
                  skeleton_length_px=float(sum(d["weight"] for _,_,d in graph.edges(data=True))),
                  fabric_angle_deg=fabric_angle,fabric_strength=fabric_strength,
                  fragment_coherence=fragment_coherence,fragment_fabric_angle_deg=fragment_fabric_angle,area_gini=gini,
                  component_areas_px=[int(a) for a in areas],protocol=PROTOCOL)
    return result
