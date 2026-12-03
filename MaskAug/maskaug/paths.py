from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json,math
import cv2,numpy as np
from .geometry import resample,pixel_graph,prune_spurs,trace_edges
from .measure import label_skeleton

RESOURCE=Path(__file__).parent/'resources'
MATERIALS=('concrete','asphalt','masonry','rock','steel')

def observed_paths(binary):
    binary=(np.asarray(binary)>0).astype(np.uint8)
    edt=cv2.distanceTransform(binary,cv2.DIST_L2,5)
    sk=label_skeleton(binary,edt)
    widths=np.maximum(1,2*edt[sk]-1)
    graph=prune_spurs(pixel_graph(sk),max(3.,float(np.median(widths))*.5) if len(widths) else 3.)
    result=[]
    for path in trace_edges(graph):
        if len(path)<16:continue
        points=np.asarray(path,float)[:,::-1]
        closed=np.linalg.norm(points[0]-points[-1])<1e-6
        simplified=cv2.approxPolyDP(points.astype(np.float32)[:,None,:],1.,closed)[:,0,:].astype(float)
        if closed and len(simplified):simplified=np.vstack([simplified,simplified[0]])
        if len(simplified)<2:continue
        local_width=float(np.median([max(1,2*edt[y,x]-1) for y,x in path]))
        result.append((simplified,local_width))
    return result

@lru_cache(maxsize=2)
def load_paths(root=None):
    root=Path(root) if root else RESOURCE
    path=root/'centerlines.npz'
    if not path.exists():return {}
    with np.load(path,allow_pickle=False) as data:return {k:data[k].copy() for k in data.files}

def rebuild_centerlines(dataset_root,output=RESOURCE,seed=20261016):
    root=Path(dataset_root);output=Path(output)
    info=json.loads((output/'priors.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(seed);atlas={};sources={};counts={}
    for material in MATERIALS:
        blocks=[];sizes=[];widths=[];provenance=[]
        for row in info['materials'][material]['rows']:
            raw=cv2.imdecode(np.fromfile(root/row['source'],np.uint8),cv2.IMREAD_GRAYSCALE)
            if raw is None:raise ValueError(f'unreadable training label: {row["source"]}')
            binary=raw>(0 if raw.max()<=1 else 127)
            observations=observed_paths(binary)
            rng.shuffle(observations);taken=0
            for points,width in observations:
                vectors=np.diff(points,axis=0);runs=np.linalg.norm(vectors,axis=1)
                headings=np.arctan2(vectors[:,1],vectors[:,0])
                turns=(np.diff(headings)+np.pi)%(2*np.pi)-np.pi
                if not len(turns):


                    block=np.zeros((8,2),np.float32);block[0,0]=runs[0]
                    blocks.append(block);sizes.append(1);widths.append(width)
                    provenance.append(row['source']);taken+=1
                    if taken>=12:break
                    continue


                for start in range(1,len(runs),6):
                    size=min(8,len(runs)-start)
                    block=np.zeros((8,2),np.float32)
                    block[:size,0]=runs[start:start+size]
                    block[:size,1]=turns[start-1:start+size-1]
                    blocks.append(block);sizes.append(size);widths.append(width)
                    provenance.append(row['source']);taken+=1
                    if taken>=12:break
                if taken>=12:break
        atlas[material]=np.stack(blocks) if blocks else np.zeros((0,8,2),np.float32)
        atlas[material+'_lengths']=np.asarray(sizes,np.int16)
        atlas[material+'_widths']=np.asarray(widths,np.float32)
        sources[material]=provenance;counts[material]=len(blocks)
        print(f'{material}: {len(blocks)} native consecutive turn/run blocks',flush=True)
    np.savez_compressed(output/'centerlines.npz',**atlas)
    info['centerline_prior']={'protocol':'native-turn-run.1','split':'train_label',
        'simplification_tolerance_px':1.,'max_block_turns':8,'seed':seed,'counts':counts,'sources':sources}
    (output/'priors.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),encoding='utf-8')
    load_paths.cache_clear()
    _path_cdf.cache_clear()
    _stair_probability.cache_clear()
    from .priors import load
    load.cache_clear()
    return info

@lru_cache(maxsize=128)
def _path_cdf(material,width):
    atlas=load_paths();scales=atlas.get(material+'_widths',np.zeros(0))
    if not len(scales):return np.zeros(0)
    weights=np.exp(-.5*(np.log(np.maximum(scales,1)/max(width,1))/.9)**2)
    return np.cumsum(weights/weights.sum())

@lru_cache(maxsize=8)
def _stair_probability(material):
    atlas=load_paths();pool=atlas.get(material,np.zeros((0,8,2)))
    lengths=atlas.get(material+'_lengths',np.zeros(0,int))
    if not len(pool):return .05
    observed=[]
    for block,size in zip(pool,lengths):
        turns=np.abs(np.degrees(block[:size,1]))
        observed.append(bool(np.any((turns>=70)&(turns<=110))))


    return float(np.clip(np.mean(observed),.05,.25))

def _run_block(material,rng,width):
    atlas=load_paths();pool=atlas.get(material,np.zeros((0,8,2)))
    if not len(pool):
        size=6;return np.column_stack([rng.uniform(4,16,size),rng.normal(0,.25,size)])
    cdf=_path_cdf(material,float(width))
    index=min(len(pool)-1,int(np.searchsorted(cdf,rng.random())))
    size=int(atlas[material+'_lengths'][index])
    sample=pool[index,:size].astype(float).copy()
    if rng.random()<.5:sample[:,1]*=-1
    if rng.random()<.5:sample=sample[::-1]
    return sample

def _staircase(a,b,rng,bend,width):
    axis=int(np.argmax(np.abs(b-a)));other=1-axis
    distance=abs(b[axis]-a[axis]);sign=np.sign(b[axis]-a[axis])
    count=max(3,min(7,int(distance/max(20,width*3))))
    partitions=rng.dirichlet(np.full(count,5.));progress=np.r_[0,np.cumsum(partitions)]
    amplitude=min(12.,max(3.,distance*bend*.45))
    levels=a[other]+(b[other]-a[other])*progress
    levels[1:-1]+=rng.uniform(-amplitude,amplitude,count-1)
    points=[a.copy()]
    for index in range(1,len(progress)):
        along=a[axis]+sign*distance*progress[index]
        p=points[-1].copy();p[axis]=along;points.append(p)
        p=p.copy();p[other]=levels[index];points.append(p)
    points[-1]=b.copy()
    return resample(points,1.)

def segmented_line(a,b,rng,bend=.1,masonry=False,material='concrete',width=4.,max_offset_px=None):
    a,b=np.asarray(a,float),np.asarray(b,float);delta=b-a
    distance=float(np.linalg.norm(delta))
    if distance<3 or bend<=0:return resample([a,b],1.)
    if masonry and distance>45 and (masonry=='joint_guided' or rng.random()<_stair_probability(material)):
        return _staircase(a,b,rng,bend,width)
    forward=delta/distance;normal=np.array([-forward[1],forward[0]])
    strength=min(1.6,math.sqrt(bend/.1))
    vertices=[np.zeros(2)];heading=0.;queue=[]
    minimum=max(2.5,width*.7)


    while vertices[-1][0]<distance-1e-7:
        if not queue:queue=list(_run_block(material,rng,width))
        run,turn=queue.pop(0)
        retention=1. if abs(turn)<1e-5 else .82
        heading=float(np.clip(retention*heading+turn*strength,-.85,.85))
        run=float(np.clip(run,minimum,max(minimum,40.)))
        advance=max(1.,run*math.cos(heading))
        advance=min(advance,distance-vertices[-1][0])
        vertices.append(vertices[-1]+np.array([advance,advance*math.tan(heading)]))
    points=np.asarray(vertices)
    points[:,1]-=points[-1,1]*(points[:,0]/distance)
    maximum=float(np.max(np.abs(points[:,1])))
    corridor=min(20.,distance*min(.13,.13*strength))
    if max_offset_px is not None:corridor=min(corridor,max_offset_px)
    if maximum>corridor:points[:,1]*=corridor/maximum
    result=a+points[:,0,None]*forward+points[:,1,None]*normal
    result[0]=a;result[-1]=b
    return resample(result,1.)

def angular_loop(center,radius,angle,rng,width,material='rock'):
    block=_run_block(material,rng,width)
    run=max(width,float(np.median(block[:,0])))
    count=int(np.clip(round(2*np.pi*radius/max(run,1)),8,18))
    increments=rng.dirichlet(np.full(count,8.))
    phase=np.r_[0,np.cumsum(increments[:-1])]*2*np.pi
    radii=radius*np.clip(1+rng.normal(0,.11,count),.8,1.2)
    local=np.column_stack([np.cos(phase),.85*np.sin(phase)])*radii[:,None]
    rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    points=np.asarray(center)+local@rotation.T
    return resample(np.vstack([points,points[0]]),1.)
