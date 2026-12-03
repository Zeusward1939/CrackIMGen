from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import time
import cv2
import numpy as np
from .schema import Request, ConstraintError, validate, angle_error
from .geometry import scene_from_hand
from .structure import resolve, build
from .render import prepare, render
from .measure import measure, PROTOCOL
from .constraints import explain

VERSION="3.1.0"

@dataclass
class Result:
    mask: np.ndarray
    skeleton: np.ndarray
    metadata: dict
    parent_mask: np.ndarray | None = None

    def save(self,directory,stem="mask",debug=False):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        for suffix,array in (("",self.mask),("_skeleton",self.skeleton*255),("_parent",self.parent_mask)):
            if suffix and not debug:continue
            if array is None:continue
            ok,encoded=cv2.imencode(".png",array)
            if not ok:raise OSError("could not encode mask")
            encoded.tofile(directory/f"{stem}{suffix}.png")
        (directory/f"{stem}.json").write_text(json.dumps(self.metadata,ensure_ascii=False,indent=2),encoding="utf-8")
        return directory/f"{stem}.png"

def _checks(request,effective,scene,measured,source=None):
    checks={}
    def exact(name,value,target):checks[name]={"target":target,"measured":value,"ok":value==target,"status":"checked"}
    def close(name,value,target,tolerance,angular=False):
        error=None if value is None else (angle_error(value,target) if angular else abs(value-target))
        checks[name]={"target":target,"measured":value,"error":error,"tolerance":tolerance,
                      "ok":error is not None and error<=tolerance,"status":"checked"}
    exact("non_empty",measured["foreground_px"]>0,True)
    if scene.target_components is not None:exact("components",measured["components"],scene.target_components)
    else:checks['components']={'target':None,'measured':measured['components'],'ok':True,'status':'observed_after_crop'}
    exact("no_pixel_debris",measured["small_components"],0)
    if request.skeleton is None:
        touched=set(measured["border_sides"])
        if effective.get('observation')=='field':
            checks['frame_observed']={'target':None,'measured':measured['border_sides'],'ok':True,'status':'observed_after_crop'}
        elif effective["frame"]=="contained":exact("frame_contained",len(touched),0)
        elif effective["frame"]=="partial":exact("frame_partial",touched==set(effective["border_sides"]),True)
        elif effective["frame"]=="through":
            pair=set(effective["border_sides"])
            exact("frame_through",any(pair<=set(p) for p in measured["through_pairs"]),True)
        else:
            exact("frame_cropped",bool(touched),True)
            if request.border_sides:exact("requested_crop_sides",set(request.border_sides)<=touched,True)
    else:
        exact("hand_cycles",measured["holes"],source["holes"])
        exact("hand_branches",measured["branch_count"],source["branch_count"])
        if request.frame!="auto":
            touched=measured["border_sides"]
            valid=(len(touched)==0 if request.frame=="contained" else
                   len(touched)==1 if request.frame=="partial" else
                   bool(touched) if request.frame=="cropped" else bool(measured["through_pairs"]))
            exact("hand_frame",valid,True)
    if request.width_px is not None:
        close("width_px",measured["width_px"],request.width_px,max(1.1,request.width_px*.16))
    if request.width_cv is not None:
        close("width_cv",measured["width_cv"],request.width_cv,max(.12,.35/effective["width_px"]))
    if request.foreground_ratio is not None:
        close("foreground_ratio",measured["foreground_ratio"],request.foreground_ratio,max(.004,request.foreground_ratio*.22))
    if request.main_angle_deg is not None:
        close("main_angle_deg",measured["main_angle_deg"],request.main_angle_deg,18.,True)
    if request.fabric_angle_deg is not None and (request.fabric_strength or 0)>=.35:
        statistic="fabric_angle_deg" if effective["topology"]=="network" else "fragment_fabric_angle_deg"
        close("fabric_angle_deg",measured[statistic],request.fabric_angle_deg,25.,True)
    if request.fabric_strength is not None:
        statistic="fabric_strength" if effective["topology"]=="network" else "fragment_coherence"
        close("fabric_strength",measured[statistic],request.fabric_strength,.28)
    for requested,statistic in (("branch_count","branch_count"),("intersection_count","intersection_count"),("cell_count","holes")):
        value=getattr(request,requested)
        if value is not None:exact(requested,measured[statistic],value)
    if request.skeleton is None and effective["topology"] in ("linear","cross","branched"):
        exact("open_topology",measured["holes"],0)
    if request.skeleton is None and effective["topology"]=="network":
        exact("network_has_cell",measured["holes"]>=1,True)
    if request.skeleton is None and effective["topology"]=="cross":
        exact("cross_has_intersection",measured["intersection_count"]>=1,True)
    if request.skeleton is None and effective["topology"]=="branched":
        exact("branched_has_junction",measured["branch_count"]>=1,True)
    return checks

def generate(request=None,*,cancel=None,**kwargs):
    if request is not None and kwargs:raise TypeError("pass Request or keyword controls, not both")
    r=request or Request(**kwargs);validate(r)
    started=time.perf_counter();original=r.to_dict();failures=[]
    control_report=explain(r)
    if r.local_model=='neural':
        from .learned import require_model
        require_model()
    source=measure(r.skeleton) if r.skeleton is not None else None
    result=None


    effective=resolve(r,np.random.default_rng(r.seed))
    if source:
        effective["components"]=source["components"];effective["topology"]="hand"
        effective['centerline_protocol']='hand_graph.1'
    hand_boundary_gain=1.
    hand_aperture_gain=1.
    for attempt in range(r.attempts):
        if cancel is not None and cancel.is_set():raise InterruptedError("generation cancelled")
        rng=np.random.default_rng(np.random.SeedSequence([r.seed,attempt,310]))
        try:
            scene=scene_from_hand(r.skeleton) if source else build(effective,rng)
            rendering_effective={**effective,'hand_boundary_gain':hand_boundary_gain,'hand_aperture_gain':hand_aperture_gain}
            prepared=prepare(scene,rendering_effective,r.seed+attempt*101,r.width_anchors)
            scale=1.


            target=effective["width_px"]
            for _ in range(7 if not r.width_anchors else 1):
                mask,sk,parent=render(prepared,scale)
                quick=measure(mask,detailed=False);width=quick["width_px"]
                if not width:break
                width_ok=abs(width-target)<=max(.45,.07*target)
                cv_ok=r.width_cv is None or abs(quick["width_cv"]-r.width_cv)<=max(.08,.3/target)
                if width_ok and cv_ok:break
                if not width_ok:scale*=float(np.clip((target+.5)/(width+.5),.6,1.5))
                if not cv_ok:
                    center=float(np.median(np.concatenate([p.widths for p in prepared])))
                    gain=float(np.clip(r.width_cv/max(quick["width_cv"],1e-6),0,1.5))
                    for p in prepared:p.widths=np.clip(center+(p.widths-center)*gain,.25*center,2.5*center)


            if r.foreground_ratio is not None and source is None and effective["frame"]=="contained":
                for _ in range(2):
                    area=float((mask>0).mean())
                    if abs(area-r.foreground_ratio)<=max(.004,.22*r.foreground_ratio):break
                    factor=float(np.clip(np.sqrt(r.foreground_ratio/max(area,1e-8)),.65,1.5))
                    for edge in scene.edges:
                        edge.points=(edge.points-128)*factor+128
                    prepared=prepare(scene,rendering_effective,r.seed+attempt*101,r.width_anchors)
                    mask,sk,parent=render(prepared,scale)
            measured=measure(mask)
            checks=_checks(r,effective,scene,measured,source)
            if source:
                guide=np.asarray(r.skeleton)>0
                recall=float(np.mean(mask[guide]>0))
                checks["hand_centerline_coverage"]={"target":1.,"measured":recall,"tolerance":.01,"ok":recall>=.99,"status":"checked"}
            if r.width_anchors:
                from skimage.morphology import skeletonize
                final_sk=skeletonize(mask>0);ys,xs=np.nonzero(final_sk)
                edt=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
                for index,(x,y,target_width) in enumerate(r.width_anchors):
                    nearest=int(np.argmin((xs-x)**2+(ys-y)**2))
                    value=float(max(1,2*edt[ys[nearest],xs[nearest]]-1))
                    tolerance=max(1.5,.22*target_width)
                    checks[f"local_width_{index}"]={"target":target_width,"measured":value,"tolerance":tolerance,
                                                    "ok":abs(value-target_width)<=tolerance,"status":"checked"}
            metadata={"method":"material spatial graph + joint geometry/aperture/sides + native parent observation",
                "version":VERSION,"protocol":PROTOCOL,"requested":original,"effective":effective,
                "measured":measured,"verification":{"passed":all(v["ok"] for v in checks.values()),"checks":checks},
                "attempts":attempt+1,"previous_failures":failures.copy(),"width_scale":scale,
                "scene":scene.diagnostics,"source_geometry":source,'control_contract':control_report,
                'local_geometry':getattr(prepared,'diagnostics',{}),
                "render_settings":{"roughness_px":r.roughness_px,"correlation_px":effective["correlation_px"],
                                   "roughness_mode":"pinned_joint_rms" if effective['roughness_pinned'] else 'empirical_native',
                                   "width_variation_mode":"pinned_cv" if effective['width_cv_pinned'] else 'empirical_local',
                                   "boundary_protocol":effective['boundary_protocol'],
                                   "centerline_protocol":effective['centerline_protocol'],
                                   'hand_boundary_gain':hand_boundary_gain if source else None,
                                   'hand_aperture_gain':hand_aperture_gain if source else None,
                                   "tortuosity":effective["tortuosity"],
                                   "semantics":"renderer settings; not independently certified morphology targets"},
                "output":{"size":[256,256],"background":0,"crack":255},
                "elapsed_seconds":time.perf_counter()-started}
            result=Result(mask,sk,metadata,parent)
            if metadata["verification"]["passed"]:return result
            failed={k:v for k,v in checks.items() if not v["ok"]}
            failures.append({"attempt":attempt+1,"failed":failed})
            if source and r.roughness_px is None and any(k in failed for k in ('hand_branches','hand_cycles')):


                hand_boundary_gain*=.55
                if attempt>=3 and r.width_cv is None and not r.width_anchors:hand_aperture_gain*=.8
        except (RuntimeError,ValueError) as exc:
            failures.append({"attempt":attempt+1,"error":str(exc)})
    if not r.strict and result is not None:
        result.metadata["previous_failures"]=failures;return result
    raise ConstraintError(f"no valid mask after {r.attempts} attempts; constraints were not relaxed: "+
                          json.dumps(failures[-1] if failures else {},ensure_ascii=False))
