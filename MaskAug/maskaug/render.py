from __future__ import annotations
from dataclasses import dataclass
import math
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .geometry import resample, normals
from .priors import load
from .joint import joint_field,load_joint

@dataclass
class PreparedEdge:
    points: np.ndarray
    normal: np.ndarray
    widths: np.ndarray
    left: np.ndarray
    right: np.ndarray
    start_tip: bool
    end_tip: bool
    component: int = 0

class PreparedScene(list):
    def __init__(self,scene):
        super().__init__()
        self.parent_bounds=scene.diagnostics.get('parent_bounds',[-128,-128,384,384])
        self.diagnostics={}
        self.junctions=[]

def _interp(values,n):
    return np.interp(np.linspace(0,1,n),np.linspace(0,1,len(values)),values)

def _native_field(pool,lengths,scales,length,rng,nominal,spacing=1.):

    count=max(2,int(math.ceil(length/spacing))+1)
    field=np.zeros((4,count),float);filled=0
    weights=np.exp(-.5*(np.log(np.maximum(scales,.5)/max(nominal,.5))/.65)**2)
    weights/=weights.sum()
    while filled<count:
        candidates=[]
        for index in rng.choice(len(pool),size=1 if filled==0 else 5,p=weights):
            sample=pool[index,:,:int(lengths[index])].astype(float).copy()
            sample=np.vstack([sample,np.full(sample.shape[1],scales[index])])
            if rng.random()<.5:sample=sample[:,::-1]
            if rng.random()<.5:sample[[1,2]]=sample[[2,1]]
            candidates.append(sample)
        if filled:

            overlap=min(10,filled,min(s.shape[1]//3 for s in candidates))
            reference=np.mean(field[:3,filled-overlap:filled],axis=1)
            sample=min(candidates,key=lambda v:float(np.linalg.norm(np.mean(v[:3,:overlap],axis=1)-reference)))
            start=filled-overlap;take=min(sample.shape[1],count-start)
            fade=(.5-.5*np.cos(np.linspace(0,np.pi,overlap)))[None,:]
            field[:,start:filled]=field[:,start:filled]*(1-fade)+sample[:,:overlap]*fade
            field[:,filled:start+take]=sample[:,overlap:take]
            filled=start+take
        else:
            sample=candidates[0];take=min(sample.shape[1],count)
            offset=int(rng.integers(sample.shape[1]-take+1))
            field[:,:take]=sample[:,offset:offset+take];filled=take
    return field

def _aperture_gain(values,target):

    if target<=0:return 0.
    log=np.log(np.clip(values/max(float(np.median(values)),1e-8),.12,4.))
    low=0.;high=4.
    for _ in range(12):
        gain=(low+high)/2
        aperture=np.exp(np.clip(log*gain,-2.5,1.5))
        if aperture.std()/aperture.mean()<target:low=gain
        else:high=gain
    return (low+high)/2

def prepare(scene, effective, seed, anchors=()):
    rng=np.random.default_rng(seed)
    _,atlas=load()
    pool=atlas.get(effective["material"],np.zeros((0,3,96)))
    native=atlas.get('native_'+effective['material'],np.zeros((0,3,96)))
    lengths=atlas.get('native_lengths_'+effective['material'],np.zeros(0,int))
    scales=atlas.get('native_scales_'+effective['material'],np.zeros(0))
    use_native=len(native)>0 and len(native)==len(lengths)==len(scales)
    prepared=PreparedScene(scene)
    for edge in scene.edges:
        points=resample(edge.points,.7)
        if len(points)<2: continue
        n=len(points)
        correlation=effective["correlation_px"]/.7
        if use_native:
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
            spacing=effective['correlation_px']/7.
            nominal=effective['width_px']*edge.width_factor
            joint=effective.get('local_model','independent')!='independent' and effective['material'] in load_joint()
            if joint:
                field=joint_field(effective['material'],points,nominal,rng,spacing,
                                  neural=effective.get('local_model')=='neural')
                w,left,right,source_scale=field
            else:
                field=_native_field(native,lengths,scales,float(arc[-1]),rng,nominal,spacing)
                positions=np.arange(field.shape[1])*spacing
                w,left,right,source_scale=[np.interp(arc,positions,v) for v in field]
            w=gaussian_filter1d(w,max(.35,nominal/10)/.7,mode='reflect')
            total=np.maximum(.15,w+left+right)


            gain=_aperture_gain(total,effective['width_cv']) if effective.get('width_cv_pinned') else 1.
            median=max(float(np.median(total)),1e-6)
            trend=np.clip(w/median,.15,3.)
            relative=np.exp(np.clip(np.log(trend)*gain,-2.5,1.5))
            widths=relative*nominal


            factor=np.sqrt(nominal*source_scale)*min(gain,1.6)*relative/trend/median
            left=left*factor;right=right*factor
            rms=float(np.sqrt(np.mean(np.r_[left,right]**2)))
            if effective.get('roughness_pinned',False):
                factor=effective['roughness_px']/max(rms,1e-6)
                left*=factor;right*=factor
            else:


                budget=min(2.,max(.5,.14*nominal))
                factor=min(1.,budget/max(rms,1e-6));left*=factor;right*=factor
        elif len(pool):
            sample=pool[int(rng.integers(len(pool)))]
            w=_interp(sample[0],n)
            left=_interp(sample[1],n);right=_interp(sample[2],n)
        else:
            w=np.exp(gaussian_filter1d(rng.normal(size=n),max(2,correlation*2)))
            left=gaussian_filter1d(rng.normal(size=n),max(1,correlation))
            right=.3*left+.7*gaussian_filter1d(rng.normal(size=n),max(1,correlation))
        if not use_native:


            w=gaussian_filter1d(w,max(1,correlation*.7))
            left=gaussian_filter1d(left,max(.5,correlation*.25))
            right=gaussian_filter1d(right,max(.5,correlation*.25))
            w=w/max(float(np.mean(w)),1e-8)-1
            spread=max(float(np.std(w)),1e-6)
            widths=np.clip(1+w/spread*effective['width_cv'],.35,2.)
            widths*=effective['width_px']*edge.width_factor
            for signal in (left,right):
                signal-=signal.mean();signal/=max(float(np.std(signal)),1e-6)
            left=np.clip(left,-2,2)*effective['roughness_px']
            right=np.clip(right,-2,2)*effective['roughness_px']
        if anchors:
            xy=np.asarray([(a[0],a[1]) for a in anchors],float)
            target=np.asarray([a[2] for a in anchors],float)
            dist=np.linalg.norm(points[:,None,:]-xy[None,:,:],axis=-1)
            nearest=np.argmin(dist,axis=1)
            blend=np.exp(-(dist[np.arange(n),nearest]/25.)**2)
            widths=widths*(1-blend)+target[nearest]*blend
        taper=np.ones(n)
        taper_length=min(18.,max(5.,effective["width_px"]*1.5))
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        if effective["width_cv"]>0:
            if edge.start_tip:taper*=np.clip(arc/taper_length,.12,1)**.5
            if edge.end_tip:taper*=np.clip((arc[-1]-arc)/taper_length,.12,1)**.5
        widths*=taper
        left*=taper;right*=taper

        for at_start,tip in ((True,edge.start_tip),(False,edge.end_tip)):
            if not tip:
                distance=arc if at_start else arc[-1]-arc
                blend=np.clip(distance/max(3.,effective['width_px']),0,1)
                left*=blend;right*=blend
        prepared.append(PreparedEdge(points,normals(points),widths,left,right,edge.start_tip,edge.end_tip,edge.component))
    if prepared and effective.get('local_model')!='independent' and not anchors and not effective.get('width_cv_pinned'):


        total=np.concatenate([p.widths+p.left+p.right for p in prepared])
        target=effective['width_cv']
        gain=float(np.clip(_aperture_gain(np.maximum(total,.1),target),.8,1.8))
        center=float(np.median(total))
        for p in prepared:
            opening=np.maximum(.2,p.widths+p.left+p.right)
            revised=center*np.exp(np.clip(np.log(opening/center)*gain,-1.8,1.1))
            p.widths=np.maximum(.4,revised-p.left-p.right)
        prepared.diagnostics.update(scene_aperture_prior_cv=target,scene_aperture_gain=gain)
    if scene.topology=='hand':
        gain=effective.get('hand_boundary_gain',1.)
        for p in prepared:p.left*=gain;p.right*=gain
        aperture_gain=effective.get('hand_aperture_gain',1.)
        if aperture_gain<1:
            center=float(np.median(np.concatenate([p.widths for p in prepared])))
            for p in prepared:p.widths=center+(p.widths-center)*aperture_gain
        prepared.diagnostics.update(hand_boundary_gain=gain,hand_aperture_gain=aperture_gain,
            hand_boundary_policy='condition unpinned side detail on final graph verification; keep explicit controls fixed')


    nodes=[]
    for edge in scene.edges:
        for point,tip in ((edge.points[0],edge.start_tip),(edge.points[-1],edge.end_tip)):
            if not tip and not any(np.linalg.norm(point-n)<1. for n in nodes):nodes.append(point)
    for node in nodes:
        incident=[]
        for i,p in enumerate(prepared):
            index=int(np.argmin(np.linalg.norm(p.points-node,axis=1)))
            if np.linalg.norm(p.points[index]-node)<1.6:incident.append((i,index))
        if len(incident)>=2:prepared.junctions.append((np.asarray(node),incident))
    prepared.diagnostics.update(local_model=effective.get('local_model','independent'),
        joint_windows_available=len(load_joint().get(effective['material'],[])),
        junctions_blended=len(prepared.junctions),junction_blend='incident_cross_sections')
    if len({p.component for p in prepared})>1:
        from scipy.spatial import cKDTree
        all_points=np.concatenate([p.points for p in prepared]);ids=np.concatenate([np.full(len(p.points),p.component) for p in prepared])
        apertures=np.concatenate([p.widths+p.left+p.right for p in prepared])
        capped=0;minimum=float('inf');pinned_risk=0
        for p in prepared:
            other=all_points[ids!=p.component]
            if not len(other):continue
            distance,near=cKDTree(other).query(p.points);minimum=min(minimum,float(distance.min()))
            opening=p.widths+p.left+p.right
            allowance=np.maximum(.4,2*distance-apertures[ids!=p.component][near]-2.)
            factor=np.minimum(1.,allowance/np.maximum(opening,.1))
            if np.any(factor<.99):
                if effective.get('width_pinned') or anchors:
                    pinned_risk+=int(np.sum(factor<.99));continue
                capped+=int(np.sum(factor<.99));p.widths*=factor;p.left*=factor;p.right*=factor
        prepared.diagnostics.update(minimum_other_system_clearance_px=minimum,clearance_capped_samples=capped,
            pinned_clearance_risk_samples=pinned_risk,clearance_policy='adapt unpinned opening; explicit targets use final connectivity verification')
    return prepared

def render(prepared, width_scale=1., size=256, supersample=2):


    bounds=getattr(prepared,'parent_bounds',[-size//2,-size//2,size*3//2,size*3//2])
    origin=np.asarray(bounds[:2],float);world=np.rint(np.asarray(bounds[2:])-origin).astype(int);s=supersample
    canvas=np.zeros((world[1]*s,world[0]*s),np.uint8)
    crop_skeleton=np.zeros((size,size),np.uint8)
    for edge in prepared:
        p=edge.points
        half=np.maximum(.45,.5*edge.widths*width_scale)
        dl=np.clip(edge.left*width_scale,-.8*half,.9*half)
        dr=np.clip(edge.right*width_scale,-.8*half,.9*half)
        left=p+edge.normal*(half+dl)[:,None]
        right=p-edge.normal*(half+dr)[:,None]
        polygon=np.vstack([left,right[::-1]])
        polygon=np.rint((polygon-origin)*s).astype(np.int32)
        cv2.fillPoly(canvas,[polygon],255,lineType=cv2.LINE_8)


        turn=np.linalg.norm(np.diff(edge.normal,axis=0),axis=1)
        risky=np.flatnonzero(turn*np.maximum(half[:-1],half[1:])>.18)
        if len(risky):
            neighborhoods=np.unique(np.clip(np.r_[risky-1,risky,risky+1],0,len(p)-2))
            for at in neighborhoods:
                quad=np.array([left[at],left[at+1],right[at+1],right[at]])
                hull=cv2.convexHull(np.rint((quad-origin)*s).astype(np.int32))
                cv2.fillConvexPoly(canvas,hull,255)
        cv2.polylines(crop_skeleton,[np.rint(p).astype(np.int32)],False,1,1,cv2.LINE_8)
    for node,incident in getattr(prepared,'junctions',[]):
        sections=[]
        for edge_index,index in incident:
            edge=prepared[edge_index];radius=max(.45,edge.widths[index]*width_scale*.5)
            reach=max(1,min(3,int(radius*.5)))
            for at in {max(0,index-reach),index,min(len(edge.points)-1,index+reach)}:
                half=max(.45,edge.widths[at]*width_scale*.5)
                left=np.clip(edge.left[at]*width_scale,-.8*half,.9*half)
                right=np.clip(edge.right[at]*width_scale,-.8*half,.9*half)
                sections.extend([edge.points[at]+edge.normal[at]*(half+left),edge.points[at]-edge.normal[at]*(half+right)])
        hull=cv2.convexHull(np.rint((np.asarray(sections)-origin)*s).astype(np.int32))
        cv2.fillConvexPoly(canvas,hull,255)


    native=cv2.resize(canvas,tuple(world),interpolation=cv2.INTER_AREA)
    native=(native>=96).astype(np.uint8)*255


    n,labels,stats,_=cv2.connectedComponentsWithStats((native==0).astype(np.uint8),connectivity=4)
    border=set(labels[0])|set(labels[-1])|set(labels[:,0])|set(labels[:,-1])
    for label in range(1,n):
        if label not in border and stats[label,cv2.CC_STAT_AREA]<=4:native[labels==label]=255
    offset=np.rint(-origin).astype(int)
    mask=native[offset[1]:offset[1]+size,offset[0]:offset[0]+size].copy()
    return mask,crop_skeleton,native
