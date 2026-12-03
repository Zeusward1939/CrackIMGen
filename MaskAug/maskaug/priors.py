from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .schema import MATERIALS
from .geometry import pixel_graph, trace_edges, resample, normals
from .measure import measure, PROTOCOL

RESOURCE = Path(__file__).parent / "resources"
FALLBACK = {
 "concrete":dict(width_px=4.,width_cv=.28,components=2,foreground_ratio=.024,holes=0),
 "asphalt":dict(width_px=7.,width_cv=.30,components=1,foreground_ratio=.035,holes=0),
 "masonry":dict(width_px=3.,width_cv=.22,components=2,foreground_ratio=.018,holes=0),
 "rock":dict(width_px=4.,width_cv=.27,components=11,foreground_ratio=.045,holes=0),
 "steel":dict(width_px=3.,width_cv=.22,components=2,foreground_ratio=.018,holes=0),
}
MIXTURE = {
 "concrete":[.35,.25,.10,.20,.10],"asphalt":[.35,.20,.10,.30,.05],
 "masonry":[.55,.20,.08,.07,.10],"rock":[.08,.07,.05,.15,.65],
 "steel":[.60,.18,.08,.04,.10],
}
FAMILIES=("linear","branched","cross","network","fragmented")

def classify(row):
    if row["components"]>=4: return "fragmented"
    if row["holes"]>=1 and row.get("branch_count",0)>=2: return "network"
    if row.get("intersection_count",0)>=1: return "cross"
    if row.get("branch_count",0)>=1: return "branched"
    return "linear"

@lru_cache(maxsize=2)
def load(root=None):
    root=Path(root) if root else RESOURCE
    if not (root/"priors.json").exists(): return {"calibrated":False,"materials":{}},{}
    info=json.loads((root/"priors.json").read_text(encoding="utf-8"))
    atlas={}
    if (root/"boundaries.npz").exists():
        with np.load(root/"boundaries.npz",allow_pickle=False) as data:
            atlas={key:data[key].copy() for key in data.files}
    return info,atlas

def sample(material, topology, rng):
    info,_=load()
    data=info.get("materials",{}).get(material,{})
    rows=data.get("rows",[])
    if topology=="auto":
        weights=np.asarray(data.get("mixture",MIXTURE[material]),float)


        weights=np.maximum(weights,.025);weights/=weights.sum()
        topology=str(rng.choice(FAMILIES,p=weights))
    eligible=[r for r in rows if r.get("topology")==topology]
    row=dict((eligible or rows)[int(rng.integers(len(eligible or rows)))]) if rows else dict(FALLBACK[material])
    row["topology"]=topology
    row["calibrated"]=bool(info.get("calibrated",False))
    row["prior_protocol"]=info.get("protocol","documented_fallback")
    row['boundary_protocol']=info.get('boundary_atlas',{}).get('protocol','length_normalized_legacy')
    row['centerline_protocol']=info.get('centerline_prior',{}).get('protocol','documented_segment_fallback')
    return row

def _normal_profiles(binary, rng):
    graph=pixel_graph(binary)
    paths=[p for p in trace_edges(graph) if len(p)>=25]
    if not paths: return []
    order=rng.permutation(len(paths))[:3]
    profiles=[]
    for index in order:
        points=resample(np.asarray(paths[index],float)[:,::-1],step=3)
        if len(points)<10: continue


        smooth=gaussian_filter1d(points,1.3,axis=0,mode="nearest")
        normal=normals(smooth)
        radii=np.arange(.5,33,.5,dtype=np.float32)
        sides=[]
        for sign in (1,-1):
            rays=points[:,None,:]+sign*normal[:,None,:]*radii[None,:,None]
            values=cv2.remap(binary.astype(np.float32),rays[:,:,0].astype(np.float32),
                             rays[:,:,1].astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            outside=values<.5
            first=np.argmax(outside,axis=1)
            first[~outside.any(axis=1)]=len(radii)-1
            sides.append(radii[first])
        widths=np.maximum(1,sides[0]+sides[1])
        med=float(np.median(widths))
        normalized_width=widths/med
        residual=[]
        for radius in sides:
            low=gaussian_filter1d(radius,max(2,len(radius)/10),mode="reflect")
            residual.append((radius-low)/max(med,1))
        src=np.linspace(0,1,len(points));dst=np.linspace(0,1,96)
        profiles.append(np.stack([np.interp(dst,src,normalized_width),
                                 np.interp(dst,src,residual[0]),np.interp(dst,src,residual[1])]).astype(np.float32))
    return profiles

def native_normal_profiles(binary, rng, max_profiles=6, joint=False):

    binary=(np.asarray(binary)>0).astype(np.uint8)
    graph=pixel_graph(binary)
    paths=[p for p in trace_edges(graph) if len(p)>=28]
    if not paths:return [],[],[]
    edt=cv2.distanceTransform(binary,cv2.DIST_L2,5)
    radii=np.arange(.25,48.25,.25,dtype=np.float32)
    field=binary.astype(np.float32)
    height,width=binary.shape
    profiles=[];lengths=[];scales=[]
    for index in rng.permutation(len(paths)):
        raw=resample(np.asarray(paths[index],float)[:,::-1],step=1.)


        points=resample(gaussian_filter1d(raw,1.2,axis=0,mode='nearest'),step=1.)
        normal=normals(gaussian_filter1d(points,1.0,axis=0,mode='nearest'))
        center=cv2.remap(field,points[:,0].astype(np.float32),points[:,1].astype(np.float32),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()
        valid=center>=.75;sides=[]
        for sign in (1,-1):
            rays=points[:,None,:]+sign*normal[:,None,:]*radii[None,:,None]
            values=cv2.remap(field,rays[:,:,0].astype(np.float32),rays[:,:,1].astype(np.float32),
                             cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            outside=values<.5;first=np.argmax(outside,axis=1)
            valid&=outside.any(axis=1)&(first>0)
            prev=np.maximum(first-1,0);row=np.arange(len(points))
            before=values[row,prev];after=values[row,first]
            fraction=np.clip((before-.5)/np.maximum(before-after,1e-6),0,1)
            radius=radii[prev]+.25*fraction
            crossing=points+sign*normal*radius[:,None]
            valid&=(crossing[:,0]>1)&(crossing[:,0]<width-2)&(crossing[:,1]>1)&(crossing[:,1]<height-2)
            sides.append(radius)
        aperture=sides[0]+sides[1]
        distance=cv2.remap(edt,points[:,0].astype(np.float32),points[:,1].astype(np.float32),
                           cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()
        valid&=(aperture>=1)&(aperture<=np.maximum(4,3.2*distance))

        for at_start,node in ((True,paths[index][0]),(False,paths[index][-1])):
            if graph.degree(node)>=3:
                trim=int(min(18,max(3,aperture[0 if at_start else -1])))
                if at_start:valid[:trim]=False
                else:valid[-trim:]=False
        transitions=np.diff(np.r_[False,valid,False].astype(np.int8))
        runs=list(zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)))
        rng.shuffle(runs)
        for start,end in runs:
            if end-start<24:continue
            length=min(96,end-start)
            start=int(rng.integers(start,end-length+1)) if end-start>length else start
            left=sides[0][start:start+length];right=sides[1][start:start+length]
            opening=left+right;median=float(np.median(opening))
            trend=gaussian_filter1d(opening,2.2,mode='reflect')
            sample=np.stack([trend/median,(left-trend/2)/median,(right-trend/2)/median])
            if joint:
                from .joint import curve_context
                context=curve_context(points)[start:start+length].T
                sample=np.vstack([sample,context])
            padded=np.zeros((5 if joint else 3,96),np.float32);padded[:,:length]=sample
            profiles.append(padded);lengths.append(length);scales.append(median)
            if len(profiles)>=max_profiles:return profiles,lengths,scales
    return profiles,lengths,scales

def rebuild_native_boundaries(dataset_root, output=RESOURCE, seed=20261015):

    root=Path(dataset_root);output=Path(output)
    info=json.loads((output/'priors.json').read_text(encoding='utf-8'))
    with np.load(output/'boundaries.npz',allow_pickle=False) as data:

        atlas={key:data[key].copy() for key in data.files if not key.startswith('native_')}
    rng=np.random.default_rng(seed);sources={};counts={}
    for material in MATERIALS:
        profiles=[];lengths=[];scales=[];source_rows=[]
        for row in info['materials'][material]['rows']:
            path=root/row['source']
            raw=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
            if raw is None:raise ValueError(f'unreadable training mask: {path}')
            binary=raw>(0 if raw.max()<=1 else 127)
            local,size,physical=native_normal_profiles(binary,rng)
            profiles.extend(local);lengths.extend(size);scales.extend(physical)
            source_rows.extend([row['source']]*len(local))
        atlas[f'native_{material}']=np.stack(profiles) if profiles else np.zeros((0,3,96),np.float32)
        atlas[f'native_lengths_{material}']=np.asarray(lengths,np.int16)
        atlas[f'native_scales_{material}']=np.asarray(scales,np.float32)
        sources[material]=source_rows;counts[material]=len(profiles)
        print(f'{material}: {len(profiles)} native 1-px paired profiles',flush=True)
    info['boundary_atlas']={'protocol':'paired-native-normal.1','step_px':1.,'max_length_px':96,
        'aperture_trend_sigma_px':2.2,'split':'train_label','seed':seed,'counts':counts,'sources':sources}
    np.savez_compressed(output/'boundaries.npz',**atlas)
    (output/'priors.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),encoding='utf-8')
    load.cache_clear()
    return info

def refresh_joint_measurements(dataset_root,output=RESOURCE):

    root=Path(dataset_root);output=Path(output)
    info=json.loads((output/'priors.json').read_text(encoding='utf-8'))
    for material in MATERIALS:
        data=info['materials'][material]
        for row in data['rows']:
            raw=cv2.imdecode(np.fromfile(root/row['source'],np.uint8),cv2.IMREAD_GRAYSCALE)
            binary=raw>(0 if raw.max()<=1 else 127)
            measured=measure(binary)
            for key in tuple(row):
                if key in measured:row[key]=measured[key]
            row['topology']=classify(row)
        counts=np.array([sum(r['topology']==t for r in data['rows']) for t in FAMILIES],float)
        data['mixture']=(counts/max(counts.sum(),1)).tolist()
        print(f'{material}: refreshed {len(data["rows"])} source rows',flush=True)
    info['protocol']=PROTOCOL
    (output/'priors.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),encoding='utf-8')
    load.cache_clear()
    return info

def calibrate(dataset_root, output=RESOURCE, per_material=200, seed=20261014):
    dataset_root=Path(dataset_root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    info={"version":3,"calibrated":True,"split":"train_label","protocol":PROTOCOL,
          "seed":seed,"materials":{},"dataset_root_at_build":str(dataset_root.resolve())}
    atlas={}
    for material in MATERIALS:
        files=sorted((dataset_root/material/"train_label").glob("*.png"))
        if not files: raise FileNotFoundError(f"training masks missing for {material}")
        picks=rng.choice(len(files),min(per_material,len(files)),replace=False)
        rows=[];profiles=[]
        for index in picks:
            path=files[int(index)]
            raw=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape!=(256,256): continue
            binary=(raw>(0 if raw.max()<=1 else 127)).astype(np.uint8)
            if binary.sum()<3: continue
            m=measure(binary)
            row={k:m[k] for k in ("components","width_px","width_cv","foreground_ratio","holes",
                 "branch_count","intersection_count","main_angle_deg","fragment_coherence","area_gini",
                 "largest_component_share","skeleton_length_px","border_sides","through_pairs","component_areas_px")}
            row["topology"]=classify(row)
            row["source"]=str(path.relative_to(dataset_root)).replace("\\","/")
            rows.append(row);profiles.extend(_normal_profiles(binary,rng))
        counts=np.asarray([sum(r["topology"]==t for r in rows) for t in FAMILIES],float)
        info["materials"][material]={"n_train_available":len(files),"n_measured":len(rows),
             "mixture":(counts/max(counts.sum(),1)).tolist(),"rows":rows}
        atlas[material]=np.stack(profiles) if profiles else np.zeros((0,3,96),np.float32)
        print(f"{material}: {len(rows)} train-only rows, {len(profiles)} normal profiles",flush=True)
    np.savez_compressed(output/"boundaries.npz",**atlas)
    (output/"priors.json").write_text(json.dumps(info,ensure_ascii=False,indent=1),encoding="utf-8")
    load.cache_clear()
    rebuild_native_boundaries(dataset_root,output,seed=seed+1)
    from .paths import rebuild_centerlines
    rebuild_centerlines(dataset_root,output,seed=seed+2)
    from .joint import rebuild_joint
    return rebuild_joint(dataset_root,output,seed=seed+3)
