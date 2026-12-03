from __future__ import annotations
import math
import cv2
import networkx as nx
import numpy as np
from scipy.spatial import Voronoi
from .geometry import Edge, Scene, curvy_line, resample
from .priors import sample
from .paths import angular_loop
from .joint import clustered_center

def _curve(e,a,b,rng,bend=None,masonry=False):
    pattern=e.get('masonry_pattern','auto')
    if e['material']=='masonry' and pattern=='free':masonry=False
    elif e['material']=='masonry' and pattern=='joint_guided':masonry='joint_guided'
    if e.get('orthogonal_network'):return resample([a,b],1.)
    return curvy_line(a,b,rng,e['tortuosity'] if bend is None else bend,masonry,
                      material=e['material'],width=e['width_px'],max_offset_px=e.get('path_corridor_px'))

def resolve(request, rng):
    row=sample(request.material,request.topology,rng)
    topology=row["topology"]
    width=float(request.width_px if request.width_px is not None else np.clip(row["width_px"],1.5,18))
    cv=float(request.width_cv if request.width_cv is not None else np.clip(row["width_cv"],.08,.42))
    count=request.components or request.crack_count or request.fragment_count
    if count is None:
        count=int(np.clip(row["components"],3,28)) if topology=="fragmented" else int(np.clip(row["components"],1,3))

        count=min(count,max(1,int(.45*256**2/(width**2*8))))
        if topology in ("network","cross"):
            count=min(count,max(1,int(.65*256**2/(width*6+45)**2)))
    frame=request.frame
    if frame=="auto":
        hits=len(row.get("border_sides",[]))
        frame="contained" if hits==0 else ("partial" if hits==1 else ("through" if row.get("through_pairs") else "cropped"))
    observed_objects=row.get('spatial',{}).get('objects',[])
    angle=float(request.main_angle_deg if request.main_angle_deg is not None else
                (observed_objects[0]['axis_deg']+rng.normal(0,8) if observed_objects else
                (rng.choice([0.,90.])+rng.normal(0,8) if request.material=="masonry" else rng.uniform(0,180))))%180
    sides=request.border_sides
    if sides is None:
        if frame=="through":
            pairs=row.get("through_pairs",[])
            sides=tuple(pairs[int(rng.integers(len(pairs)))]) if request.frame=="auto" and request.main_angle_deg is None and pairs else (("left","right") if min(angle,180-angle)<45 else ("top","bottom"))
        elif frame=="partial":
            compatible=["left","right"] if min(angle,180-angle)<45 else ["top","bottom"]
            sides=(str(rng.choice(compatible)),)
        elif frame=="cropped":sides=tuple(row.get("border_sides") or ["left","right"])
        else: sides=()
    if frame=="through" and request.main_angle_deg is None:
        pair=set(sides)
        horizontal=min(angle,180-angle)<45
        if pair=={"left","right"} and not horizontal:angle=(angle+90)%180
        if pair=={"top","bottom"} and horizontal:angle=(angle+90)%180
    branch=request.branch_count or int(np.clip(row.get("branch_count",2),1,4))
    cross=request.intersection_count or 1
    cells=request.cell_count or int(np.clip(row.get("holes",1),1,5))
    density=float(request.foreground_ratio if request.foreground_ratio is not None else np.clip(row["foreground_ratio"],.003,.15))
    roughness=float(request.roughness_px if request.roughness_px is not None else
                    min(1.2,width*{"rock":.07,"masonry":.065,"steel":.06,"concrete":.09,"asphalt":.12}[request.material]))
    if request.width_cv==0 and request.roughness_px is None:roughness=0.
    field_mode=request.observation=='field' or (request.observation=='auto' and request.skeleton is None and request.frame=='auto'
        and all(getattr(request,k) is None for k in ('components','crack_count','fragment_count','branch_count','intersection_count','cell_count','foreground_ratio','main_angle_deg','fabric_angle_deg')))
    spatial=row.get('spatial',{}) if request.layout_model=='material' else {}
    return {"material":request.material,"topology":topology,"width_px":width,"width_cv":cv,
            "components":int(count),"frame":frame,"border_sides":tuple(sides),"main_angle_deg":angle,
            "branch_count":branch,"intersection_count":cross,"cell_count":cells,
            "foreground_ratio":density,"roughness_px":roughness,"correlation_px":request.correlation_px,
            "tortuosity":float(request.tortuosity if request.tortuosity is not None else
                               {"masonry":.12,"rock":.13,"steel":.055,"concrete":.10,"asphalt":.11}[request.material]),
            "fabric_angle_deg":request.fabric_angle_deg,"fabric_strength":request.fabric_strength or 0.,
            "width_pinned":request.width_px is not None,"density_pinned":request.foreground_ratio is not None,
            "roughness_pinned":request.roughness_px is not None,
            "width_cv_pinned":request.width_cv is not None,
            "main_angle_pinned":request.main_angle_deg is not None,
            "fragment_area_weights":row.get("component_areas_px"),
            "sampled_holes":int(row.get("holes",0)),
            "sampled_branches":int(row.get("branch_count",0)),
            "reference_source":row.get("source"),"calibrated":row["calibrated"],
            "prior_protocol":row["prior_protocol"],"boundary_protocol":row['boundary_protocol'],
            "centerline_protocol":row.get('centerline_protocol','documented_segment_fallback'),
            'local_model':request.local_model,'layout_model':request.layout_model,
            'masonry_pattern':request.masonry_pattern,
            'observation':'field' if field_mode else 'conditioned','parent_size':request.parent_size,
            'spatial_objects':spatial.get('objects',[]),'spatial_pairs':spatial.get('nearest_pairs',[]),
            'spatial_cells':spatial.get('cells',[]),'source_group':row.get('source_group'),
            'component_semantics':'observed after natural crop' if field_mode else 'fixed generated systems'}

def _slots(count, margin, size=256):
    columns=int(math.ceil(math.sqrt(count)));rows=int(math.ceil(count/columns))
    width=(size-2*margin)/columns;height=(size-2*margin)/rows
    return [(margin+(i%columns)*width,margin+(i//columns)*height,
             margin+(i%columns+1)*width,margin+(i//columns+1)*height) for i in range(count)]

def _ray(center, angle, bounds):
    x0,y0,x1,y1=bounds
    center=np.asarray(center,float);vector=np.array([math.cos(angle),math.sin(angle)])
    intersections=[]
    for axis, values in ((0,(x0,x1)),(1,(y0,y1))):
        if abs(vector[axis])<1e-7: continue
        for value in values:
            t=(value-center[axis])/vector[axis]
            p=center+t*vector
            if x0-1e-5<=p[0]<=x1+1e-5 and y0-1e-5<=p[1]<=y1+1e-5: intersections.append((t,p))
    intersections.sort(key=lambda v:v[0])
    return intersections[0][1],intersections[-1][1]

def _border_point(side, rng, outside=False):
    u=float(rng.uniform(35,221));offset=-50 if outside else 0
    return np.array({"left":(offset,u),"right":(256-offset,u),"top":(u,offset),"bottom":(u,256-offset)}[side],float)

def _main(effective, rng, bounds, framed=False):
    size=effective.get('domain_size',256)
    x0,y0,x1,y1=bounds
    center=np.array([(x0+x1)/2,(y0+y1)/2])
    angle=math.radians(effective["main_angle_deg"])
    a,b=_ray(center,angle,bounds)
    frame=effective["frame"] if framed else "contained"
    if frame=="through":


        a,b=_ray(center,angle,(0,0,size-1,size-1))
        delta=(b-a)/max(np.linalg.norm(b-a),1e-8)
        a-=delta*50;b+=delta*50
        pair=effective["border_sides"]
        if pair and set(pair) not in ({"left","right"},{"top","bottom"}):
            corner_x=0. if "left" in pair else 255.
            corner_y=0. if "top" in pair else 255.
            sx=1. if corner_x==0 else -1.;sy=1. if corner_y==0 else -1.
            ratio=abs(math.tan(angle)) if effective.get("main_angle_pinned") else rng.uniform(.4,2.5)
            ratio=float(np.clip(ratio,.08,12))
            maximum=min(210.,210./ratio)
            dx=rng.uniform(max(5,maximum*.3),maximum);dy=dx*ratio
            a=np.array([corner_x+sx*dx,corner_y]);b=np.array([corner_x,corner_y+sy*dy])
            delta=(b-a)/max(np.linalg.norm(b-a),1e-8)
            a-=delta*50;b+=delta*50
    elif frame in ("partial","cropped"):
        side=effective["border_sides"][0]
        entry=_border_point(side,rng,False)
        vector=np.array([math.cos(angle),math.sin(angle)])
        axis=0 if side in ("left","right") else 1
        sign=1 if side in ("left","top") else -1
        if vector[axis]*sign<0: vector=-vector
        if abs(vector[axis])<.08:
            vector=np.array([sign,0.]) if axis==0 else np.array([0.,sign])
        aa,bb=_ray(entry,math.atan2(vector[1],vector[0]),(0,0,size-1,size-1))
        far=max((aa,bb),key=lambda p:np.dot(p-entry,vector))
        a=entry-vector*50;b=entry+(far-entry)*.72
    else:
        shrink=float(rng.uniform(.65,.92));a=center+(a-center)*shrink;b=center+(b-center)*shrink
        if effective.get('length_budget_px') is not None:
            chord=float(np.linalg.norm(b-a))
            fit=float(np.clip(effective['length_budget_px']/max(chord,1),.12,1))
            a=center+(a-center)*fit;b=center+(b-center)*fit
    masonry=effective["material"]=="masonry" and effective["tortuosity"]>.07 and frame!="through"
    return _curve(effective,a,b,rng,masonry=masonry),frame

def _linear_or_branch(e, rng):
    margin=min(65,max(14,e["width_px"]*1.5+5))
    if min(e["main_angle_deg"],180-e["main_angle_deg"])<45:
        slots=[(margin,margin+i*(256-2*margin)/e["components"],256-margin,
                margin+(i+1)*(256-2*margin)/e["components"]) for i in range(e["components"])]
    else:
        slots=[(margin+i*(256-2*margin)/e["components"],margin,
                margin+(i+1)*(256-2*margin)/e["components"],256-margin) for i in range(e["components"])]
    edges=[]
    for component,bounds in enumerate(slots):
        if e["frame"]!="contained":
            if component==0:bounds=(margin,margin,256-margin,256-margin)
            else:
                theta=math.radians(e["main_angle_deg"])
                normal=np.array([-math.sin(theta),math.cos(theta)])
                offset=((component+1)//2)*(1 if component%2 else -1)*(e["width_px"]*2.5+18)
                center=np.array([128.,128.])+normal*offset
                center=np.clip(center,margin+8,256-margin-8)
                half=np.minimum(center-margin,256-margin-center)
                bounds=(center[0]-half[0],center[1]-half[1],center[0]+half[0],center[1]+half[1])
        local=dict(e)
        areas=e.get('fragment_area_weights')
        shares=np.sort(np.asarray(areas,float))[::-1] if areas else np.ones(e['components'])
        if len(shares)!=e['components']:
            shares=np.interp(np.linspace(0,1,e['components']),np.linspace(0,1,len(shares)),shares)
        shares/=max(shares.sum(),1e-8)
        budget=e['foreground_ratio']*256**2/max(e['width_px'],1)*shares[component]
        if e['width_pinned'] and not e['density_pinned']:budget=max(budget,e['width_px']*2.8)


        local['length_budget_px']=budget
        if e["frame"]=="cropped" and component<len(e["border_sides"]):
            local["frame"]="partial";local["border_sides"]=(e["border_sides"][component],)
        points,frame=_main(local,rng,bounds,framed=component==0 or e["frame"]=="cropped" and component<len(e["border_sides"]))
        edges.append(Edge(points,frame=="contained",frame!="through",component,"primary"))
        if e["topology"]=="branched":
            n=e["branch_count"]//e["components"]+int(component<e["branch_count"]%e["components"])
            x0,y0,x1,y1=bounds
            for i in range(n):
                index=int((i+1)*len(points)/(n+1))
                start=points[index];tangent=points[min(len(points)-1,index+3)]-points[max(0,index-3)]
                angle=math.atan2(tangent[1],tangent[0])+(1 if i%2==0 else -1)*rng.uniform(.7,1.3)
                length=rng.uniform(22,55)*max(.45,1/e["components"]**.4)
                end=start+length*np.array([math.cos(angle),math.sin(angle)])
                end=np.clip(end,[x0+4,y0+4],[x1-4,y1-4])
                branch=_curve(e,start,end,rng,e["tortuosity"]*.6)
                edges.append(Edge(branch,False,True,component,"branch",rng.uniform(.65,.95)))
    return Scene(edges,e["topology"],e["components"],e["frame"],e["border_sides"])

def _cross(e,rng):
    edges=[];margin=max(14,e["width_px"]*1.5)
    for component,bounds in enumerate(_slots(e["components"],margin,e.get('domain_size',256))):
        points,frame=_main(e,rng,bounds,framed=component==0)
        edges.append(Edge(points,frame=="contained",frame!="through",component,"primary"))
        for i in range(e["intersection_count"]):
            index=int((i+1)*len(points)/(e["intersection_count"]+1))
            center=points[index]


            tangent=points[min(len(points)-1,index+3)]-points[max(0,index-3)]
            angle=math.atan2(tangent[1],tangent[0])+rng.uniform(1.0,1.45)
            arm=max(12,min(65,(len(points)/(e["intersection_count"]+1))*.5))
            vector=np.array([math.cos(angle),math.sin(angle)])
            asymmetry=rng.uniform(.55,1.5) if e.get('layout_model')=='material' else 1.
            a=np.clip(center-arm*vector*asymmetry,[bounds[0]+3,bounds[1]+3],[bounds[2]-3,bounds[3]-3])
            b=np.clip(center+arm*vector/asymmetry,[bounds[0]+3,bounds[1]+3],[bounds[2]-3,bounds[3]-3])
            secondary=float(rng.uniform(.5,.85)) if e.get('layout_model')=='material' else .85

            edges.extend([Edge(_curve(e,a,center,rng,.04),True,False,component,"cross_arm",secondary),
                          Edge(_curve(e,center,b,rng,.04),False,True,component,"cross_arm",secondary)])
    return Scene(edges,"cross",e["components"],e["frame"],e["border_sides"])

def _clip(a,b,bounds):
    x0,y0,x1,y1=bounds;delta=b-a;lo=0.;hi=1.
    for p,q in ((-delta[0],a[0]-x0),(delta[0],x1-a[0]),(-delta[1],a[1]-y0),(delta[1],y1-a[1])):
        if abs(p)<1e-12:
            if q<0:return None
        elif p<0:lo=max(lo,q/p)
        else:hi=min(hi,q/p)
    return (a+lo*delta,a+hi*delta) if lo<=hi else None

def _joint_grid(bounds,rng,width):

    x0,y0,x1,y1=bounds
    from .paths import _run_block
    run=_run_block('masonry',rng,width)[:,0]
    spacing=float(np.clip(np.percentile(run,80)*2,max(25,width*5),90))
    height=spacing*rng.uniform(.45,.7)
    ys=np.linspace(y0,y1,max(3,int((y1-y0)/height)+1))
    columns=max(3,int((x1-x0)/spacing)+1)
    base=np.linspace(x0,x1,columns);half=(base[1]-base[0])*.5
    strips=[]
    for row in range(len(ys)-1):
        x=base+(half if row%2 else 0)
        strips.append(x[(x>=x0)&(x<=x1)])
    g=nx.Graph()
    for row,y in enumerate(ys):
        xs={x0,x1}
        if row:xs.update(strips[row-1])
        if row<len(strips):xs.update(strips[row])
        nodes=[(float(x),float(y)) for x in sorted(xs)]
        for a,b in zip(nodes,nodes[1:]):g.add_edge(a,b,weight=np.linalg.norm(np.subtract(a,b))*rng.uniform(.8,1.2))
    for row,xs in enumerate(strips):
        for x in xs:
            a=(float(x),float(ys[row]));b=(float(x),float(ys[row+1]))
            g.add_edge(a,b,weight=float(ys[row+1]-ys[row])*rng.uniform(.8,1.2))
    return g,spacing

def _network(e,rng):
    edges=[];candidate_cycles=[]
    margin=min(70,max(14,e["width_px"]*1.4+5))
    for component,bounds in enumerate(_slots(e["components"],margin,e.get('domain_size',256))):
        x0,y0,x1,y1=bounds;gap=4
        bounds=(x0+gap,y0+gap,x1-gap,y1-gap)
        x0,y0,x1,y1=bounds
        count=max(10,8+e["cell_count"]*2)
        sites=rng.uniform([x0,y0],[x1,y1],(count,2))
        if e.get('layout_model')=='material':
            cells=e.get('spatial_cells') or []
            if len(cells)>=2:
                centers=np.array([c['center'] for c in cells])
                take=min(count//2,len(centers))
                sites[:take]=[x0,y0]+centers[:take]*[x1-x0,y1-y0]+rng.normal(0,3,(take,2))
            else:


                focus=rng.uniform([x0,y0],[x1,y1],2)
                take=count//3
                sites[:take]=focus+rng.normal(0,min(x1-x0,y1-y0)*.18,(take,2))
            sites=np.clip(sites,[x0+1,y0+1],[x1-1,y1-1])


        halo=np.array([[x0-256,y0-256],[x1+256,y0-256],[x0-256,y1+256],[x1+256,y1+256],
                       [(x0+x1)/2,y0-256],[(x0+x1)/2,y1+256],[x0-256,(y0+y1)/2],[x1+256,(y0+y1)/2]])
        orthogonal=e['material']=='masonry' and e.get('masonry_pattern')=='joint_guided'
        if e['material']=='masonry' and e.get('masonry_pattern','auto')=='auto' and e.get('layout_model')=='material':
            from .paths import _stair_probability
            orthogonal=rng.random()<_stair_probability('masonry')
        local_curve=dict(e);local_curve['orthogonal_network']=orthogonal
        if orthogonal:g,spacing=_joint_grid(bounds,rng,e['width_px'])
        else:
            vor=Voronoi(np.vstack([sites,halo]));g=nx.Graph()
            for ridge in vor.ridge_vertices:
                if len(ridge)!=2 or min(ridge)<0:continue
                clipped=_clip(vor.vertices[ridge[0]],vor.vertices[ridge[1]],bounds)
                if clipped is None:continue
                a,b=clipped
                if np.linalg.norm(a-b)<3:continue
                ka=tuple(np.round(a,3));kb=tuple(np.round(b,3))
                g.add_edge(ka,kb,weight=float(np.linalg.norm(a-b))*rng.uniform(.8,1.2))
        if not g:raise RuntimeError("network candidate graph is empty")
        group=max(nx.connected_components(g),key=len);g=g.subgraph(group).copy()
        if e["fabric_angle_deg"] is not None:
            center=np.array([(x0+x1)/2,(y0+y1)/2])
            angle=math.radians(e["fabric_angle_deg"])
            rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
            points=np.asarray(list(g.nodes),float)-center
            points[:,1]*=max(.16,(1-.85*e["fabric_strength"])**2)
            points=points@rotation.T
            extent=np.max(np.abs(points),axis=0)
            fit=min((x1-x0)*.47/max(extent[0],1),(y1-y0)*.47/max(extent[1],1))
            mapped={old:tuple(np.round(new,3)) for old,new in zip(g.nodes,points*fit+center)}
            g=nx.relabel_nodes(g,mapped)
        tree=nx.minimum_spanning_tree(g)
        extra=[(a,b) for a,b in g.edges if not tree.has_edge(a,b)]
        rng.shuffle(extra)
        target=max(0,e["cell_count"]//e["components"]+(component<e["cell_count"]%e["components"]))
        for a,b in extra[:target]:tree.add_edge(a,b)
        if e.get('domain_size',256)>256:
            budget=e['foreground_ratio']*e['domain_size']**2/max(e['width_px'],1)
            def total_length():return sum(np.linalg.norm(np.subtract(a,b)) for a,b in tree.edges)
            while total_length()>budget:
                leaves=[p for p,d in tree.degree if d==1]
                if not leaves:break
                tree.remove_node(leaves[int(rng.integers(len(leaves)))])
        candidate_cycles.append(len(extra[:target]))
        for a,b in sorted(tree.edges):
            points=_curve(local_curve,a,b,rng,min(.025,e["tortuosity"]*.15))
            edges.append(Edge(points,tree.degree(a)==1,tree.degree(b)==1,component,"network"))
        if component==0 and e["frame"]!="contained":
            for side in e["border_sides"]:
                axis=0 if side in ("left","right") else 1
                sign=1 if side in ("left","top") else -1
                node=min(tree.nodes,key=lambda p:sign*p[axis])
                exit=np.asarray(node,float).copy();exit[axis]=-50 if sign==1 else 306
                edges.append(Edge(_curve(e,node,exit,rng,.018),False,False,component,"crop_extension"))
    return Scene(edges,"network",e["components"],e["frame"],e["border_sides"],
                 {"candidate_cycle_count":sum(candidate_cycles),"graph_source":"staggered_mortar_guide" if orthogonal else "material_cell_seeds_planar_tree_with_chords"})

def _fragmented(e,rng):
    count=e["components"];w=e["width_px"]
    size=e.get('domain_size',256)
    e=dict(e)
    if count>=12 and e['foreground_ratio']>=.08:


        e['path_corridor_px']=max(3.,w)


    empirical=e.get("fragment_area_weights")
    if empirical and len(empirical)>=3:
        weights=np.interp(np.linspace(0,1,count),np.linspace(0,1,len(empirical)),np.sort(empirical))
        weights*=rng.lognormal(0,.12,count)
    else:weights=rng.lognormal(0,1.15,count)
    weights/=weights.sum()
    total=np.clip(e["foreground_ratio"]*size**2/max(w,1),count*8,count*100)
    lengths=np.clip(total*weights,5,160)
    order=np.argsort(-lengths);lengths=lengths[order]
    occupied=np.zeros((size,size),np.uint8);edges=[];placed_centers=[]
    margin=max(8,w*1.4)
    branch_budget=min(6,e.get("sampled_branches",0))
    for component,length in enumerate(lengths):
        placed=False
        for placement_attempt in range(180):
            cropped_component=e["frame"]=="cropped" and component<len(e["border_sides"])
            if component==0 and e["frame"]!="contained" or cropped_component:
                local=dict(e)
                if cropped_component:local["frame"]="partial";local["border_sides"]=(e["border_sides"][component],)
                points,frame=_main(local,rng,(margin,margin,256-margin,256-margin),True)
                if frame=="partial":
                    inside=np.flatnonzero(np.all((points>=0)&(points<=255),axis=1))
                    if len(inside):
                        start=inside[0];points=points[:min(len(points),start+max(5,int(length)))]
            else:
                center=clustered_center(e,rng,placed_centers,size,margin,placement_attempt)
                strength=e["fabric_strength"]
                if e["fabric_angle_deg"] is not None:
                    if strength<.53:kappa=2*strength+strength**3+5*strength**5/6
                    elif strength<.85:kappa=-.4+1.39*strength+.43/(1-strength)
                    else:kappa=1/max(1e-3,strength**3-4*strength**2+3*strength)
                    angle=.5*rng.vonmises(math.radians(e["fabric_angle_deg"])*2,kappa)
                elif e.get('spatial_objects'):
                    obj=e['spatial_objects'][int(rng.integers(min(8,len(e['spatial_objects']))))]
                    angle=math.radians(obj['axis_deg'])+rng.normal(0,.13)
                else:angle=rng.uniform(0,np.pi)
                vector=np.array([math.cos(angle),math.sin(angle)])
                a=center-length*.5*vector;b=center+length*.5*vector
                if np.any(np.minimum(a,b)<margin) or np.any(np.maximum(a,b)>size-margin):continue
                if e["material"]=="rock" and component>=1 and component<=min(e["sampled_holes"],2):


                    radius=max(w*2.2,min(24,length/(2*np.pi)))
                    points=angular_loop(center,radius,angle,rng,w,e['material'])
                    if np.any(points<margin) or np.any(points>size-margin):continue
                else:


                    straight=np.zeros_like(occupied)
                    cv2.line(straight,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),1,max(3,int(w*2.4+3)))
                    if (straight&occupied).any():continue
                    points=_curve(e,a,b,rng,e["tortuosity"]*.35)
                frame="contained"
            probe=np.zeros_like(occupied)
            cv2.polylines(probe,[np.rint(points).astype(np.int32)],False,1,max(3,int(w*2.4+3)))
            if np.any(probe & occupied):continue
            others=occupied.copy();occupied|=probe
            closed=np.linalg.norm(points[0]-points[-1])<1
            edges.append(Edge(points,frame=="contained" and not closed,frame!="through" and not closed,component,"fragment"))


            if e["material"]=="rock" and branch_budget>0 and length>=max(25,w*5):
                inside=np.flatnonzero(np.all((points>margin)&(points<size-margin),axis=1))
                for index in inside[len(inside)//3:2*len(inside)//3: max(1,len(inside)//6)]:
                    if branch_budget<=0:break
                    start=points[index]
                    tangent=points[min(len(points)-1,index+2)]-points[max(0,index-2)]
                    angle=math.atan2(tangent[1],tangent[0])+rng.choice([-1,1])*rng.uniform(.6,1.15)
                    tip=start+rng.uniform(max(12,w*3),max(18,w*6))*np.array([math.cos(angle),math.sin(angle)])
                    tip=np.clip(tip,margin,size-margin)
                    if np.linalg.norm(tip-start)<w*2:continue
                    arm=_curve(e,start,tip,rng,.04)
                    arm_probe=np.zeros_like(occupied)
                    cv2.polylines(arm_probe,[np.rint(arm).astype(np.int32)],False,1,max(3,int(w*2.4+3)))
                    if (arm_probe&others).any():continue
                    occupied|=arm_probe;edges.append(Edge(arm,False,True,component,"rock_branch",.7))
                    branch_budget-=1
            placed_centers.append(np.mean(points,axis=0));placed=True;break
        if not placed:raise RuntimeError(f"cannot place component {component+1}/{count} at width {w:.1f}")
    return Scene(edges,"fragmented",count,e["frame"],e["border_sides"],
                 {"fragment_model":"empirical_pair_layout+axial_groups+size_hierarchy+irregular_closed_polygons",
                  "path_corridor_px":e.get('path_corridor_px')})

def _add_satellites(scene,e,rng):
    desired=e["components"]
    occupied=np.zeros((256,256),np.uint8)
    width=e["width_px"]
    for edge in scene.edges:
        cv2.polylines(occupied,[np.rint(edge.points).astype(np.int32)],False,1,max(3,int(width*2.6+6)))
    for component in range(1,desired):
        for _ in range(220):
            margin=max(8,width*1.7)
            center=rng.uniform(margin,256-margin,2)
            angle=rng.uniform(0,np.pi)
            if e["fabric_angle_deg"] is not None:angle=math.radians(e["fabric_angle_deg"])+rng.normal(0,.45)
            size=rng.uniform(max(6,width),max(12,min(45,width*5)))
            vector=np.array([math.cos(angle),math.sin(angle)])
            a=center-vector*size/2;b=center+vector*size/2
            if np.any(np.minimum(a,b)<margin) or np.any(np.maximum(a,b)>256-margin):continue
            points=_curve(e,a,b,rng,.04)
            probe=np.zeros_like(occupied)
            cv2.polylines(probe,[np.rint(points).astype(np.int32)],False,1,max(3,int(width*2.4+5)))
            if (probe&occupied).any():continue
            occupied|=probe;scene.edges.append(Edge(points,True,True,component,"satellite",.8));break
        else:raise RuntimeError("no free space for requested satellite components")
    scene.target_components=desired;scene.diagnostics["satellite_components"]=desired-1
    return scene

def build_conditioned(effective,rng):
    family=effective["topology"]
    if family in ("linear","branched"):scene=_linear_or_branch(effective,rng)
    elif family in ("cross","network"):
        primary=dict(effective);primary["components"]=1
        scene=_cross(primary,rng) if family=="cross" else _network(primary,rng)
        if effective["components"]>1:scene=_add_satellites(scene,effective,rng)
    else:scene=_fragmented(effective,rng)
    scene.diagnostics['centerline_model']='native consecutive turn/run segment growth'
    scene.diagnostics['centerline_protocol']=effective['centerline_protocol']
    return scene

def build(effective,rng):
    if effective.get('observation')=='field':
        from .observation import build_field
        return build_field(effective,rng)
    scene=build_conditioned(effective,rng)
    scene.diagnostics['observation']='conditioned_window_with_parent_extensions'
    return scene
