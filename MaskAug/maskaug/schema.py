from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any
import math

MATERIALS = ("concrete", "asphalt", "masonry", "rock", "steel")
TOPOLOGIES = ("auto", "linear", "branched", "cross", "network", "fragmented")
FRAMES = ("auto", "contained", "partial", "through", "cropped")
SIDES = ("left", "right", "top", "bottom")

@dataclass
class Request:
    material: str = "concrete"
    topology: str = "auto"

    crack_count: int | None = None
    fragment_count: int | None = None
    branch_count: int | None = None
    intersection_count: int | None = None
    cell_count: int | None = None

    components: int | None = None
    main_angle_deg: float | None = None
    fabric_angle_deg: float | None = None
    fabric_strength: float | None = None
    frame: str = "auto"
    border_sides: tuple[str, ...] | None = None
    width_px: float | None = None
    width_cv: float | None = None
    foreground_ratio: float | None = None
    roughness_px: float | None = None
    correlation_px: float = 7.0
    tortuosity: float | None = None
    seed: int = 42
    size: int = 256
    attempts: int = 12
    observation: str = "auto"
    parent_size: int = 512
    local_model: str = "joint"
    layout_model: str = "material"
    masonry_pattern: str = "auto"

    skeleton: Any = field(default=None, repr=False, compare=False)
    width_anchors: list[tuple[float, float, float]] = field(default_factory=list)
    strict: bool = True

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if k != "skeleton"}

class ConstraintError(ValueError):
    pass

def validate(r: Request):
    if r.material not in MATERIALS: raise ConstraintError(f"material must be one of {MATERIALS}")
    if r.topology not in TOPOLOGIES: raise ConstraintError(f"topology must be one of {TOPOLOGIES}")
    if r.frame not in FRAMES: raise ConstraintError(f"frame must be one of {FRAMES}")
    if r.observation not in ('auto','field','conditioned'):raise ConstraintError('observation must be auto, field or conditioned')
    if r.local_model not in ('joint','independent','neural'):raise ConstraintError('local_model must be joint, independent or neural')
    if r.layout_model not in ('material','uniform'):raise ConstraintError('layout_model must be material or uniform')
    if r.masonry_pattern not in ('auto','free','joint_guided'):raise ConstraintError('masonry_pattern must be auto, free or joint_guided')
    if r.masonry_pattern!='auto' and r.material!='masonry':raise ConstraintError('masonry_pattern applies only to masonry')
    if r.parent_size not in (512,768):raise ConstraintError('parent_size must be 512 or 768 native pixels')
    pinned_structure=any(getattr(r,k) is not None for k in ('components','crack_count','fragment_count','branch_count','intersection_count','cell_count','foreground_ratio'))
    if r.observation=='field' and (r.skeleton is not None or pinned_structure or r.frame!='auto'):
        raise ConstraintError('natural field crops require unpinned counts, density and frame; choose conditioned observation for exact controls')
    if r.size != 256: raise ConstraintError("CrackCraft export requires a 256 x 256 mask")
    if not isinstance(r.seed, int) or r.seed < 0: raise ConstraintError("seed must be a nonnegative integer")
    if not 1 <= r.attempts <= 100: raise ConstraintError("attempts must be in [1, 100]")
    applicability = {
        "crack_count": ("linear", "branched"),
        "fragment_count": ("fragmented",),
        "branch_count": ("branched",),
        "intersection_count": ("cross",),
        "cell_count": ("network",),
        "main_angle_deg": ("linear", "branched", "cross"),
        "fabric_angle_deg": ("network", "fragmented"),
        "fabric_strength": ("network", "fragmented"),
    }
    if r.skeleton is None:
        for name, allowed in applicability.items():
            if getattr(r, name) is not None and r.topology not in allowed:
                raise ConstraintError(f"{name} applies to {allowed}; {r.topology} uses a different semantic control")
    else:
        for name in applicability:
            if getattr(r, name) is not None:
                raise ConstraintError(f"{name} is defined by the supplied skeleton; edit the skeleton instead")
        if r.border_sides is not None:raise ConstraintError("border contacts are defined by the supplied skeleton")
        if r.components is not None:
            import cv2
            import numpy as np
            actual=cv2.connectedComponents((np.asarray(r.skeleton)>0).astype(np.uint8),connectivity=8)[0]-1
            if r.components!=actual:raise ConstraintError("components conflicts with the supplied skeleton")
    for name in ("crack_count", "fragment_count", "branch_count", "intersection_count", "cell_count", "components"):
        value = getattr(r, name)
        if value is not None:
            maximum = 40 if name in ("fragment_count", "components") else (16 if name == "branch_count" else 8)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ConstraintError(f"{name} must be an integer in [1, {maximum}]")
    for count in (r.crack_count, r.fragment_count):
        if count is not None and r.components is not None and count != r.components:
            raise ConstraintError("object/fragment count and connected-component count disagree")
    limits = {"width_px": (1, 48), "width_cv": (0, .65), "foreground_ratio": (.001, .40),
              "roughness_px": (0, 5), "correlation_px": (2, 48), "tortuosity": (0, 1),
              "main_angle_deg": (0, 180), "fabric_angle_deg": (0, 180), "fabric_strength": (0, 1)}
    for name, (low, high) in limits.items():
        value = getattr(r, name)
        if value is not None and (not math.isfinite(value) or not low <= value <= high):
            raise ConstraintError(f"{name} must be finite and in [{low}, {high}]")
    if r.fabric_strength is not None and r.fabric_angle_deg is None:
        raise ConstraintError("fabric_strength requires fabric_angle_deg")
    if r.border_sides:
        if len(set(r.border_sides)) != len(r.border_sides) or any(s not in SIDES for s in r.border_sides):
            raise ConstraintError("border_sides must contain distinct left/right/top/bottom sides")
        if r.frame == "contained": raise ConstraintError("contained cracks cannot request border contact")
        if r.frame == "partial" and len(r.border_sides) != 1: raise ConstraintError("partial requires one border side")
        if r.frame == "through" and len(r.border_sides) != 2: raise ConstraintError("through requires a pair of border sides")
    if r.main_angle_deg is not None and r.border_sides:
        sides = set(r.border_sides)
        angle = r.main_angle_deg % 180
        if sides == {"left", "right"} and abs(angle-90) < 20:
            raise ConstraintError("a near-vertical main path cannot connect left and right borders")
        if sides == {"top", "bottom"} and min(angle, 180-angle) < 20:
            raise ConstraintError("a near-horizontal main path cannot connect top and bottom borders")
        if sides in ({"left","top"},{"right","bottom"}) and angle<=90:
            raise ConstraintError("this adjacent border pair requires a negative-slope main axis (90–180 degrees)")
        if sides in ({"left","bottom"},{"right","top"}) and angle>=90:
            raise ConstraintError("this adjacent border pair requires a positive-slope main axis (0–90 degrees)")
        if len(sides)==1:
            side=next(iter(sides))
            if side in ("left","right") and abs(math.cos(math.radians(angle)))<.08:
                raise ConstraintError("a near-vertical straight course cannot enter from a left/right border")
            if side in ("top","bottom") and abs(math.sin(math.radians(angle)))<.08:
                raise ConstraintError("a near-horizontal straight course cannot enter from a top/bottom border")
    count = r.components or r.fragment_count or r.crack_count or 1
    width = r.width_px or (4 if r.material != "asphalt" else 7)
    if count * width * width * 8 > .65 * r.size**2:
        raise ConstraintError("too many wide disconnected objects for this frame; reduce count or width")
    if r.cell_count and width * math.sqrt(r.cell_count) > 70:
        raise ConstraintError("requested width would close the network cells; reduce width or cell_count")
    if r.width_anchors and r.skeleton is None:
        raise ConstraintError("local width anchors require a supplied skeleton")
    if r.width_anchors and r.width_cv==0 and r.width_px is not None:
        if any(abs(a[2]-r.width_px)>1 for a in r.width_anchors):
            raise ConstraintError("uniform width conflicts with a different local width anchor")
    for x, y, width in r.width_anchors:
        if not (0 <= x < r.size and 0 <= y < r.size and 1 <= width <= 48):
            raise ConstraintError("width anchors are (x, y, width_px) inside the canvas, width in [1,48]")
        import numpy as np
        ys,xs=np.nonzero(np.asarray(r.skeleton)>0)
        if not len(xs) or np.min((xs-x)**2+(ys-y)**2)>16:
            raise ConstraintError("a local width anchor must lie on or within 4 pixels of the drawn skeleton")
    if r.roughness_px is not None and r.width_px is not None and r.roughness_px>.22*r.width_px+.4:
        raise ConstraintError("boundary perturbation is too large for the requested aperture; reduce roughness or increase width")
    if r.frame=='through' and r.width_cv==0 and r.foreground_ratio is not None and r.width_px is not None:
        minimum_width=max(1.,r.width_px-max(1.1,.16*r.width_px))
        conservative_footprint=.5*256*minimum_width/256**2
        if r.foreground_ratio+max(.004,.22*r.foreground_ratio)<conservative_footprint:
            raise ConstraintError('uniform through-going aperture conflicts with the requested foreground area; increase area or release width/frame')

def angle_error(a, b):
    return abs((a - b + 90) % 180 - 90)
