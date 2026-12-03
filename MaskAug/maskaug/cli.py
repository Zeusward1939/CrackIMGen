from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import hashlib
import json
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from .schema import Request, MATERIALS, TOPOLOGIES, FRAMES, ConstraintError
from .engine import generate, VERSION
from .measure import measure
from .priors import calibrate, RESOURCE

def read_mask(path):
    raw=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
    if raw is None:raise OSError(f"cannot read {path}")
    if raw.shape!=(256,256):raise ValueError("skeleton must be 256 x 256; resize deliberately before generation")
    return (raw>(0 if raw.max()<=1 else 127)).astype(np.uint8)

def contact_sheet(paths, destination, columns=5):
    paths=list(paths)[:30]
    if not paths:return
    columns=min(columns,len(paths));rows=int(np.ceil(len(paths)/columns))
    tile=256;label=28
    canvas=np.full((rows*(tile+label),columns*tile,3),240,np.uint8)
    for i,path in enumerate(paths):
        raw=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
        if raw is None:continue
        y=(i//columns)*(tile+label);x=(i%columns)*tile
        canvas[y+label:y+label+tile,x:x+tile]=raw[:,:,None]
        meta=json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        e=meta["effective"];m=meta["measured"]
        label_text=f"{e['material']} {e['topology']} C={m['components']} W={m['width_px']:.1f}"
        cv2.putText(canvas,label_text,(x+4,y+19),cv2.FONT_HERSHEY_SIMPLEX,.41,(20,20,20),1,cv2.LINE_AA)
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    ok,encoded=cv2.imencode(".png",canvas)
    if ok:encoded.tofile(destination)

def _run_job(r,path,output,stem,fingerprint,debug=False,cancel=None):
    t0=time.perf_counter()
    try:
        result=generate(r,cancel=cancel);result.save(path.parent,stem)
        if debug:result.save(output/'debug'/r.material,stem,debug=True)
        return {'id':stem,'status':'ok','path':str(path.relative_to(output)).replace('\\','/'),
                'fingerprint':fingerprint,'material':r.material,'topology':result.metadata['effective']['topology'],
                'seed':r.seed,'attempts':result.metadata['attempts'],'seconds':time.perf_counter()-t0,'verified':True}
    except ConstraintError as exc:
        return {'id':stem,'status':'failed','material':r.material,'seed':r.seed,'fingerprint':fingerprint,
                'error':str(exc),'seconds':time.perf_counter()-t0}

def batch(request, output, samples=8, materials=None, strategy="random", debug=False, resume=False,
          progress=None, cancel=None,workers=1):
    if not isinstance(workers,int) or not 1<=workers<=8:raise ValueError('workers must be an integer in [1,8]')
    if not request.strict:raise ConstraintError('batch exports require strict verification; use generate(strict=False) only for debug inspection')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest_path=output/"manifest.json"
    previous=json.loads(manifest_path.read_text(encoding="utf-8")) if resume and manifest_path.exists() else {}
    previous_entries={entry["id"]:entry for entry in previous.get("entries",[])}
    materials=tuple(materials or (request.material,))
    paths=[];entries=[];started=time.perf_counter()
    library_digest=hashlib.sha256()
    for asset in sorted(RESOURCE.iterdir()):
        if asset.suffix in ('.json','.npz','.pt'):
            library_digest.update(asset.name.encode());library_digest.update(asset.read_bytes())
    library_hash=library_digest.hexdigest()
    source_digest=hashlib.sha256()
    for module in sorted(Path(__file__).parent.glob("*.py")):
        source_digest.update(module.name.encode());source_digest.update(module.read_bytes())
    engine_hash=source_digest.hexdigest()
    if resume and previous and any(previous.get(k)!=v for k,v in
        (('version',VERSION),('library_hash',library_hash),('engine_hash',engine_hash))):
        raise ConstraintError('resume requires the same engine and complete prior/model library; use a new output directory after updates')
    def checkpoint():
        manifest={"version":VERSION,"library_hash":library_hash,"engine_hash":engine_hash,"requested":request.to_dict(),
            "strategy":strategy,"requested_samples":samples,"complete":len(entries)==samples,
            "generated":sum(e["status"]=="ok" for e in entries),
            "failed":sum(e["status"]=="failed" for e in entries),"entries":entries,
            "workers":workers,"elapsed_seconds":time.perf_counter()-started}
        temporary=output/"manifest.tmp.json"
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        temporary.replace(manifest_path)
        return manifest
    plans=[]
    for index in range(samples):
        material=materials[index%len(materials)]
        topology=request.topology
        if strategy=="coverage":topology=TOPOLOGIES[1:][(index//len(materials))%5]
        r=replace(request,material=material,topology=topology,seed=request.seed+index*1009)
        stem=f"{material}_{index:06d}"
        path=output/material/"test_label"/f"{stem}.png"
        fingerprint=hashlib.sha256(json.dumps({"request":r.to_dict(),"version":VERSION,"library":library_hash,"engine":engine_hash},sort_keys=True).encode()).hexdigest()
        if r.skeleton is not None:fingerprint=hashlib.sha256((fingerprint+hashlib.sha256(np.asarray(r.skeleton).tobytes()).hexdigest()).encode()).hexdigest()
        old=previous_entries.get(stem)
        if resume and old and old.get("fingerprint")!=fingerprint:
            raise ConstraintError("resume requires identical controls and prior version; use a new output directory for changed conditions")
        reusable=old if resume and old and old.get('fingerprint')==fingerprint and old['status']=='ok' and path.exists() else None
        if path.exists() and not resume:raise FileExistsError(f'output already exists: {path}; use a new directory or --resume')
        plans.append((r,path,stem,fingerprint,reusable))
    executor=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) if workers>1 else None
    futures={};scheduled=0
    try:
        for index,(r,path,stem,fingerprint,reusable) in enumerate(plans):
            if cancel is not None and cancel.is_set():break
            if executor:
                while scheduled<min(samples,index+workers*2):
                    rr,pp,ss,ff,old=plans[scheduled]
                    if old is None:futures[scheduled]=executor.submit(_run_job,rr,pp,output,ss,ff,debug)
                    scheduled+=1
            if reusable:entry=reusable
            else:
                try:entry=futures.pop(index).result() if executor else _run_job(r,path,output,stem,fingerprint,debug,cancel)
                except InterruptedError:break
            entries.append(entry)
            if entry['status']=='ok':paths.append(path)
            checkpoint()
            if progress:progress(index+1,samples,entry)
    finally:
        if executor:
            for future in futures.values():future.cancel()
            executor.shutdown(wait=True,cancel_futures=True)
    manifest=checkpoint();contact_sheet(paths,output/"preview.png")
    return manifest

def parser():
    p=argparse.ArgumentParser(description="MaskAug 3 — material-conditioned controllable crack masks")
    p.add_argument("--material",choices=(*MATERIALS,"all"),default="concrete")
    p.add_argument("--topology",choices=TOPOLOGIES,default="auto")
    for name in ("crack_count","fragment_count","branch_count","intersection_count","cell_count","components"):
        p.add_argument("--"+name.replace("_","-"),type=int)
    for name in ("main_angle_deg","fabric_angle_deg","fabric_strength","width_px","width_cv","foreground_ratio","roughness_px","tortuosity"):
        p.add_argument("--"+name.replace("_","-"),type=float)
    p.add_argument("--frame",choices=FRAMES,default="auto")
    p.add_argument("--border-sides",nargs="+",choices=("top","bottom","left","right"))
    p.add_argument("--correlation-px",type=float,default=7.)
    p.add_argument('--observation',choices=('auto','field','conditioned'),default='auto')
    p.add_argument('--parent-size',type=int,choices=(512,768),default=512)
    p.add_argument('--local-model',choices=('joint','independent','neural'),default='joint')
    p.add_argument('--layout-model',choices=('material','uniform'),default='material')
    p.add_argument('--masonry-pattern',choices=('auto','free','joint_guided'),default='auto')
    p.add_argument('--workers',type=int,choices=range(1,9),default=1)
    p.add_argument('--explain',action='store_true',help='show control priorities/feasibility without generating files')
    p.add_argument("--input-skeleton",type=Path)
    p.add_argument("--width-anchors",type=Path,help="JSON list of [x,y,width_px]")
    p.add_argument("--samples",type=int,default=8)
    p.add_argument("--strategy",choices=("random","coverage"),default="random")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out-dir",type=Path,default=None)
    p.add_argument("--save-debug",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--calibrate",type=Path,help="build priors from <root>/<material>/train_label only")
    p.add_argument("--per-material",type=int,default=200)
    p.add_argument("--audit",type=Path,help="remeasure saved PNGs in a MaskAug 3 batch")
    return p

def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if args.calibrate:
        calibrate(args.calibrate,per_material=args.per_material);return 0
    if args.audit:
        records=[]
        for path in sorted(args.audit.glob("*/test_label/*.png")):
            raw=read_mask(path);m=measure(raw)
            meta=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            mismatch={k:[meta["measured"].get(k),value] for k,value in m.items() if meta["measured"].get(k)!=value}
            records.append({"path":str(path),"same_measurement":not mismatch,"differences":mismatch})
        (args.audit/"independent_audit.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
        print(f"independently remeasured {len(records)} PNGs; exact agreement {sum(r['same_measurement'] for r in records)}/{len(records)}")
        return 0 if records and all(r["same_measurement"] for r in records) else 1
    if args.samples<1:p.error("samples must be positive")
    controls={key:getattr(args,key) for key in Request.__dataclass_fields__
              if hasattr(args,key) and getattr(args,key) is not None}
    controls["material"]="concrete" if args.material=="all" else args.material
    if args.border_sides:controls["border_sides"]=tuple(args.border_sides)
    if args.input_skeleton:controls["skeleton"]=read_mask(args.input_skeleton)
    if args.width_anchors:controls["width_anchors"]=json.loads(args.width_anchors.read_text(encoding="utf-8"))
    output=args.out_dir or Path("generated")/("maskaug3_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    request=Request(**controls)
    if args.explain:
        from .constraints import explain
        print(json.dumps(explain(request),ensure_ascii=False,indent=2));return 0
    manifest=batch(request,output,args.samples,MATERIALS if args.material=="all" else None,
        args.strategy,args.save_debug,args.resume,
        progress=lambda i,n,e:print(f"{i}/{n} {e['material']} {e['status']}",flush=True),workers=args.workers)
    print(f"saved {manifest['generated']} verified masks; {manifest['failed']} failed requests; {output.resolve()}")
    return 1 if manifest["failed"] else 0

if __name__=="__main__":raise SystemExit(main())
