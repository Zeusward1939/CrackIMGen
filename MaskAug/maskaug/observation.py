from __future__ import annotations
import math
import cv2,numpy as np
from .geometry import Scene,Edge

def _field_lines(e,rng):
    from .structure import _curve,_ray
    size=e['domain_size'];width=e['width_px'];margin=max(8,width*1.5)
    budget=e['foreground_ratio']*size**2/max(width,1)
    theta=math.radians(e['main_angle_deg'])


    crossings=e['foreground_ratio']*256*(abs(math.cos(theta))+abs(math.sin(theta)))/max(width,1)
    count=max(1,min(40,int(round(max(.25,e['components']-crossings)*(size/256)**2))))
    objects=e.get('spatial_objects') or []
    edges=[]
    for component in range(count):
        center=rng.uniform(margin,size-margin,2)
        angle=math.radians(e['main_angle_deg'])
        if objects:
            angle=math.radians(objects[component%len(objects)]['axis_deg'])+rng.normal(0,.1)
        elif component:angle+=rng.normal(0,.22)
        branch_allowance=1.35 if e['topology']=='branched' else 1.
        desired=np.clip(budget/count/branch_allowance*rng.uniform(.8,1.2),width*3,size*1.5)
        vector=np.array([math.cos(angle),math.sin(angle)])
        a=center-vector*desired*.5;b=center+vector*desired*.5
        points=_curve(e,a,b,rng,masonry=e['material']=='masonry')
        edges.append(Edge(points,True,True,component,'field_primary'))
        if e['topology']=='branched':
            number=max(1,int(e['branch_count']*size/256/count))
            for _ in range(number):
                i=int(rng.integers(max(1,len(points)//5),max(2,len(points)*4//5)))
                tangent=points[min(i+3,len(points)-1)]-points[max(i-3,0)]
                heading=math.atan2(tangent[1],tangent[0])+rng.choice([-1,1])*rng.uniform(.55,1.35)
                low=max(12,width*2)
                length=rng.uniform(low,max(low+1,24,min(90,desired*.45)))
                tip=np.clip(points[i]+length*np.array([math.cos(heading),math.sin(heading)]),margin,size-margin)
                edges.append(Edge(_curve(e,points[i],tip,rng),False,True,component,'field_branch',rng.uniform(.5,.85)))
    return Scene(edges,e['topology'],count,'contained')

def _preview(scene,size,width):
    mask=np.zeros((size,size),np.uint8)
    for edge in scene.edges:
        cv2.polylines(mask,[np.rint(edge.points).astype(np.int32)],False,1,max(1,round(width*edge.width_factor)))
    return mask

def build_field(e,rng):
    from .structure import _network,_fragmented,_cross
    from .measure import measure
    size=e.get('parent_size',512)
    local=dict(e);local['domain_size']=size;local['frame']='contained';local['border_sides']=()
    if e['topology']=='network':
        local['components']=1;local['cell_count']=max(3,round(e['cell_count']*(size/256)**2))
        scene=_network(local,rng)
    elif e['topology']=='fragmented':
        average_length=e['foreground_ratio']*256**2/max(e['width_px']*e['components'],1)
        visibility=1+average_length*1.27/256
        local['components']=min(100,max(6,round(e['components']*(size/256)**2/visibility)))
        local['spatial_phase']=rng.uniform(0,256,2).tolist()
        scene=_fragmented(local,rng)
    elif e['topology']=='cross':
        local['components']=max(1,round(e['components']*size/256))
        scene=_cross(local,rng)
    else:scene=_field_lines(local,rng)
    parent=_preview(scene,size,e['width_px'])
    candidates=[]
    for _ in range(32):
        x,y=rng.integers(12,size-256-11,2)
        crop=parent[y:y+256,x:x+256]
        area=float(crop.mean())
        if area<.001 or area>.4:continue
        n,_,stats,_=cv2.connectedComponentsWithStats(crop,connectivity=8)
        if np.any(stats[1:,cv2.CC_STAT_AREA]<3):continue


        score=abs(math.log(area/max(e['foreground_ratio'],.002)))
        score+=.25*abs(math.log(max(1,n-1)/max(1,e['components'])))
        candidates.append((score,int(x),int(y)))
    if not candidates:raise RuntimeError('no nonempty native parent-field crop')
    candidates.sort()
    eligible=[]
    weights=np.exp(-np.array([c[0] for c in candidates])*3);weights/=weights.sum()
    order=rng.choice(len(candidates),min(12,len(candidates)),replace=False,p=weights)
    for index in order:
        score,x,y=candidates[index]
        family=e['topology']
        stats=measure(parent[y:y+256,x:x+256],detailed=family in ('cross','branched'))
        ok=(stats['holes']>=1 if family=='network' else stats['intersection_count']>=1 if family=='cross' else
            stats['branch_count']>=1 if family=='branched' else stats['holes']==0 if family=='linear' else stats['components']>=3)
        if ok:
            eligible.append((score,x,y));break
    if not eligible:raise RuntimeError('parent crops do not show the requested topology')
    weights=np.exp(-np.array([c[0] for c in eligible]));weights/=weights.sum()
    _,x,y=eligible[int(rng.choice(len(eligible),p=weights))]
    origin=np.array([x,y])
    for edge in scene.edges:edge.points=edge.points-origin
    scene.target_components=None
    scene.frame='natural_crop';scene.border_sides=()
    scene.diagnostics.update(observation='native_parent_field',parent_size=[size,size],
        crop_origin_px=[x,y],parent_bounds=[-x,-y,size-x,size-y],
        native_pixel_scale=1.,candidate_crops=len(candidates),topology_eligible_crops=len(eligible),
        sampled_reference_components=e['components'],sampled_reference_foreground_ratio=e['foreground_ratio'],
        count_policy='observed in final crop; explicit count requests use conditioned observation')
    return scene
