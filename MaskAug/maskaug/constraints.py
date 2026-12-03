from __future__ import annotations
from .schema import validate

def explain(request):
    validate(request)
    hard={};targets={};settings={};priors=[]
    for name in ('components','crack_count','fragment_count','branch_count','intersection_count','cell_count','frame','border_sides'):
        value=getattr(request,name)
        if value is not None and value!='auto':hard[name]=value
    if request.skeleton is not None:hard['skeleton']='fixed input geometry'
    if request.width_anchors:targets['width_anchors']={'values':request.width_anchors,'tolerance':'max(1.5 px, 22%)'}
    for name in ('width_px','width_cv','foreground_ratio','main_angle_deg','fabric_angle_deg','fabric_strength'):
        value=getattr(request,name)
        if value is None:priors.append(name)
        else:
            tolerance=({'width_px':max(1.1,.16*value),'width_cv':max(.12,.35/(request.width_px or 4)),
                        'foreground_ratio':max(.004,.22*value),'main_angle_deg':18.,
                        'fabric_angle_deg':25.,'fabric_strength':.28})[name]
            targets[name]={'value':value,'tolerance':tolerance}
    for name in ('roughness_px','correlation_px','tortuosity','local_model','layout_model'):
        settings[name]=getattr(request,name)
    warnings=[]
    count=request.components or request.crack_count or request.fragment_count or 1
    if request.foreground_ratio is not None and request.width_px is not None:
        budget=request.foreground_ratio*256**2/request.width_px
        if budget/count<request.width_px*4:
            warnings.append('small length budget per object: counts/aperture/area may require compact objects; feasibility is confirmed on the final PNG')
    if request.width_px and request.width_px>=16:
        warnings.append('wide-aperture local observations are sparse; extrapolation is reported rather than certified as realistic')
    return {'protocol':'constraint-priorities.1','hard':hard,'toleranced_targets':targets,
            'renderer_settings':settings,'sampled_attributes':priors,'warnings':warnings,
            'failure_policy':'finite retries; no relaxation of explicit controls'}
