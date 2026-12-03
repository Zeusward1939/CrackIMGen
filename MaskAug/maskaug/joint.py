from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json, math
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from .geometry import resample

RESOURCE=Path(__file__).parent/'resources'
WINDOW=48

def curve_context(points):
    points=np.asarray(points,float)
    if len(points)<3:return np.zeros((len(points),2))
    p=gaussian_filter1d(points,1.,axis=0,mode='nearest')
    output=[]
    for step in (4,12):
        step=min(step,max(1,(len(p)-1)//2))
        before=p-np.vstack([np.repeat(p[:1],step,axis=0),p[:-step]])
        after=np.vstack([p[step:],np.repeat(p[-1:],step,axis=0)])-p
        a=np.arctan2(before[:,1],before[:,0]);b=np.arctan2(after[:,1],after[:,0])
        turn=(b-a+np.pi)%(2*np.pi)-np.pi
        turn[:step]=turn[step];turn[-step:]=turn[-step-1]
        output.append(np.clip(turn,-1.5,1.5))
    return np.column_stack(output)

def source_group(source):
    return Path(source).stem.split('__')[0]

def spatial_descriptor(binary):
    n,labels,stats,centers=cv2.connectedComponentsWithStats(binary.astype(np.uint8),connectivity=8)
    objects=[]
    for i in range(1,n):
        area=int(stats[i,cv2.CC_STAT_AREA])
        if area<5:continue
        yy,xx=np.nonzero(labels==i);p=np.column_stack([xx,yy]).astype(float)
        p-=p.mean(0);eig,vec=np.linalg.eigh(p.T@p/max(len(p),1));v=vec[:,-1]
        objects.append({'center':(centers[i]/256).round(5).tolist(),'area':area,
            'axis_deg':float(np.degrees(np.arctan2(v[1],v[0]))%180),
            'extent_px':float(max(3,4*np.sqrt(eig[-1])))})
    objects=sorted(objects,key=lambda o:-o['area'])[:60]
    nearest=[]
    if len(objects)>=2:
        p=np.array([o['center'] for o in objects])*256
        distance=np.linalg.norm(p[:,None]-p[None,:],axis=-1);np.fill_diagonal(distance,np.inf)
        for i,j in enumerate(distance.argmin(1)):
            nearest.append({'delta_px':(p[j]-p[i]).round(3).tolist(),
                'axis_offset_deg':float((objects[j]['axis_deg']-objects[i]['axis_deg']+90)%180-90)})
    inv=(binary==0).astype(np.uint8)
    nb,bg,bgs,bc=cv2.connectedComponentsWithStats(inv,connectivity=4)
    border=set(bg[0])|set(bg[-1])|set(bg[:,0])|set(bg[:,-1])
    cells=[{'center':(bc[i]/256).round(5).tolist(),'area':int(bgs[i,cv2.CC_STAT_AREA])}
           for i in range(1,nb) if i not in border and bgs[i,cv2.CC_STAT_AREA]>12]
    return {'objects':objects,'nearest_pairs':nearest,'cells':sorted(cells,key=lambda c:-c['area'])[:40]}

def rebuild_joint(dataset_root,output=RESOURCE,seed=20261017):
    from .priors import native_normal_profiles,load
    root=Path(dataset_root);output=Path(output)
    info=json.loads((output/'priors.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(seed);atlas={};provenance={};counts={}
    for material,data in info['materials'].items():
        patches=[];scales=[];sources=[]
        for row in data['rows']:
            raw=cv2.imdecode(np.fromfile(root/row['source'],np.uint8),cv2.IMREAD_GRAYSCALE)
            if raw is None:raise ValueError(row['source'])
            binary=(raw>(0 if raw.max()<=1 else 127)).astype(np.uint8)
            row['spatial']=spatial_descriptor(binary)
            row['source_group']=source_group(row['source'])
            local,lengths,widths=native_normal_profiles(binary,rng,max_profiles=8,joint=True)
            for patch,length,width in zip(local,lengths,widths):
                if length<WINDOW:continue
                for start in range(0,length-WINDOW+1,24):
                    part=patch[:,start:start+WINDOW].copy()

                    median=float(np.median(part[0]+part[1]+part[2]))
                    part[:3]/=max(median,.1)
                    patches.append(part);scales.append(width*median);sources.append(row['source'])
        atlas[material]=np.stack(patches).astype(np.float32)
        atlas[material+'_widths']=np.array(scales,np.float32)
        provenance[material]=sources;counts[material]=len(patches)
        print(material,'joint windows',len(patches),flush=True)
    np.savez_compressed(output/'joint.npz',**atlas)
    info['joint_prior']={'protocol':'geometry-aperture-sides.1','split':'train_label',
        'step_px':1.,'window_px':WINDOW,'channels':['aperture_trend','left_residual','right_residual','turn_4px','turn_12px'],
        'seed':seed,'counts':counts,'sources':provenance,'spatial_protocol':'component-pair-fabric.1'}
    (output/'priors.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),encoding='utf-8')
    load.cache_clear();load_joint.cache_clear();retrieval.cache_clear()
    return info

@lru_cache(maxsize=2)
def load_joint(root=None):
    path=(Path(root) if root else RESOURCE)/'joint.npz'
    if not path.exists():return {}
    with np.load(path,allow_pickle=False) as data:return {k:data[k].copy() for k in data.files}

def descriptor(context,width):
    context=np.asarray(context)
    return np.array([np.log(max(width,.5))*.7,context[:,0].mean(),
        np.abs(context[:,0]).mean()*2,np.std(context[:,0]),
        context[:,1].mean(),np.abs(context[:,1]).mean()],float)

@lru_cache(maxsize=8)
def retrieval(material):
    atlas=load_joint();original=atlas[material];widths=atlas[material+'_widths']
    variants=[]
    for reverse,reflect in ((False,False),(True,False),(False,True),(True,True)):
        samples=original[:,:,::-1].copy() if reverse else original.copy()
        if reverse!=reflect:
            samples[:,[1,2]]=samples[:,[2,1]];samples[:,3:]*=-1
        variants.append(samples)
    pool=np.concatenate(variants);scales=np.tile(widths,4)
    context=pool[:,3:]
    descriptors=np.column_stack([np.log(np.maximum(scales,.5))*.7,context[:,0].mean(1),
        np.abs(context[:,0]).mean(1)*2,context[:,0].std(1),context[:,1].mean(1),np.abs(context[:,1]).mean(1)])
    return pool,scales,cKDTree(descriptors)

def joint_field(material,points,nominal,rng,spacing=1.,neural=False):
    physical=resample(points,spacing)
    context=curve_context(physical)
    pool,scales,tree=retrieval(material)
    count=len(physical);field=np.zeros((4,count));filled=0
    while filled<count:
        start=max(0,filled-8);take=min(WINDOW,count-start)
        condition=context[start:start+take]
        query=descriptor(condition,nominal)
        _,indices=tree.query(query,k=min(24,len(pool)))
        indices=np.atleast_1d(indices)

        errors=np.array([np.mean(np.abs(pool[i,3:,:take].T-condition)) for i in indices])
        weights=np.exp(-(errors-errors.min())/.12);weights/=weights.sum()
        index=int(rng.choice(indices,p=weights));sample=pool[index,:,:take].copy()
        if neural:
            from .learned import decode_local
            sample[:3]=decode_local(material,condition,nominal,rng)
        values=np.vstack([sample[:3],np.full(take,scales[index])])
        overlap=filled-start
        if overlap:
            fade=(.5-.5*np.cos(np.linspace(0,np.pi,overlap)))[None,:]
            field[:,start:filled]=field[:,start:filled]*(1-fade)+values[:,:overlap]*fade
        field[:,filled:start+take]=values[:,overlap:];filled=start+take
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    native_arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(physical,axis=0),axis=1))]
    return np.array([np.interp(arc,native_arc,row) for row in field])

def clustered_center(e,rng,placed,size,margin,attempt):

    objects=e.get('spatial_objects') or []
    pairs=e.get('spatial_pairs') or []

    if pairs and placed and attempt<75 and rng.random()<.72:
        reference=placed[int(rng.integers(len(placed)))]
        delta=np.array(pairs[int(rng.integers(len(pairs)))]['delta_px'],float)
        if rng.random()<.5:delta=-delta
        delta*=rng.uniform(.75,1.25)
        center=reference+delta+rng.normal(0,3,2)
    elif objects and rng.random()<.65:
        obj=objects[int(rng.integers(len(objects)))]

        tile=np.floor(rng.uniform(0,max(1,size/256),2))*256
        center=(tile+np.array(obj['center'])*256+np.array(e.get('spatial_phase',[0,0])))%size+rng.normal(0,12,2)
    else:center=rng.uniform(margin,size-margin,2)
    return np.clip(center,margin,size-margin)
