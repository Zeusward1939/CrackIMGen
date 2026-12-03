from __future__ import annotations
import cv2,numpy as np
from scipy.stats import spearmanr
from .measure import measure
from .paths import observed_paths
from .geometry import resample
from .joint import spatial_descriptor
from .priors import native_normal_profiles

def shape_features(mask):
    binary=(np.asarray(mask)>0).astype(np.uint8);base=measure(binary)
    spatial=spatial_descriptor(binary);objects=spatial['objects'];pairs=spatial['nearest_pairs']
    cells=spatial['cells'];nn=None;alignment=None
    if pairs:
        nn=float(np.mean([np.linalg.norm(p['delta_px']) for p in pairs])/(.5*np.sqrt(256**2/len(objects))))
        alignment=float(np.mean([np.cos(2*np.radians(p['axis_offset_deg'])) for p in pairs]))
    occupancy=binary.reshape(4,64,4,64).sum((1,3)).astype(float)
    grid_cv=float(occupancy.std()/max(occupancy.mean(),1e-8))
    turns={4:[],8:[],16:[]};edges=[]
    for points,width in observed_paths(binary):
        if width>12:continue
        p=resample(points,1.);length=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
        if length<24:continue
        edges.append(float(length))
        for step in turns:
            if len(p)<step*2+2:continue
            vector=p[step:]-p[:-step];h=np.arctan2(vector[:,1],vector[:,0])
            delta=np.abs((h[step:]-h[:-step]+np.pi)%(2*np.pi)-np.pi)
            turns[step].append(float(np.degrees(np.percentile(delta,90))))
    profiles,lengths,_=native_normal_profiles(binary,np.random.default_rng(1701),max_profiles=3,joint=True)
    correlations=[];gradients=[];rough=[];side=[]
    for p,n in zip(profiles,lengths):
        aperture=p[0,:n]+p[1,:n]+p[2,:n];curvature=np.abs(p[3,:n])
        if np.std(aperture)>.01 and np.std(curvature)>.01:
            correlations.append(float(spearmanr(aperture,curvature).statistic))
        gradients.append(float(np.percentile(np.abs(np.diff(aperture)),90)))
        rough.append(float(np.sqrt(np.mean(p[1:3,:n]**2))))
        if np.std(p[1,:n])>1e-5 and np.std(p[2,:n])>1e-5:side.append(float(np.corrcoef(p[1,:n],p[2,:n])[0,1]))
    def median(x):return float(np.median(x)) if x else None
    return {**base,'border_contact_count':len(base['border_sides']),'has_through_pair':float(bool(base['through_pairs'])),
        'spatial_nn_ratio':nn,'neighbor_axis_alignment':alignment,'occupancy_grid_cv':grid_cv,
        'trace_length_median_px':median(edges),'width_turn_spearman':median(correlations),
        'aperture_gradient_p90':median(gradients),'boundary_residual_rms_relative':median(rough),
        'side_residual_correlation':median(side),
        **{f'turn_p90_deg_{k}px':median(v) for k,v in turns.items()},
        'cell_area_median_px':median([c['area'] for c in cells])}
