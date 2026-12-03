from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
from .schema import MATERIALS,ConstraintError
from .joint import WINDOW,RESOURCE

def model_class():
    import torch
    from torch import nn
    class LocalCVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=nn.Sequential(nn.Conv1d(11,32,5,padding=2),nn.SiLU(),
                nn.Conv1d(32,64,4,stride=2,padding=1),nn.SiLU(),
                nn.Conv1d(64,64,4,stride=2,padding=1),nn.SiLU())
            self.mu=nn.Conv1d(64,8,1);self.logvar=nn.Conv1d(64,8,1)
            self.decoder=nn.Sequential(nn.Conv1d(16,64,5,padding=2),nn.SiLU(),
                nn.Conv1d(64,64,5,padding=2),nn.SiLU(),nn.Conv1d(64,32,5,padding=2),
                nn.SiLU(),nn.Conv1d(32,3,3,padding=1))
        def decode(self,z,condition):
            z=torch.nn.functional.interpolate(z,size=condition.shape[-1],mode='linear',align_corners=False)
            return self.decoder(torch.cat([z,condition],1))
        def forward(self,target,condition):
            h=self.encoder(torch.cat([target,condition],1));mu=self.mu(h);lv=self.logvar(h).clamp(-8,5)
            z=mu+torch.randn_like(mu)*torch.exp(lv*.5)
            return self.decode(z,condition),mu,lv
    return LocalCVAE

def condition_array(material,context,width):
    context=np.asarray(context,float);n=len(context)
    c=np.zeros((8,n),np.float32);c[:2]=context.T
    c[2]=np.log(max(width,.5))/3
    c[3+MATERIALS.index(material)]=1
    return c

@lru_cache(maxsize=1)
def require_model():
    try:import torch
    except ImportError as exc:raise ConstraintError('learning extra is required for local_model=neural: install maskaug-geometric[learning]') from exc

    if torch.get_num_threads()>4:torch.set_num_threads(4)
    path=RESOURCE/'local_cvae.pt';manifest=RESOURCE/'local_cvae.json'
    if not path.exists() or not manifest.exists():raise ConstraintError('trained local CVAE weights are missing; run tools/train_local_cvae.py')
    spec=json.loads(manifest.read_text(encoding='utf-8'))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['weights_sha256']:
        raise ConstraintError('local CVAE weight fingerprint mismatch')
    if hashlib.sha256((RESOURCE/'joint.npz').read_bytes()).hexdigest()!=spec['joint_atlas_sha256']:
        raise ConstraintError('local CVAE atlas fingerprint mismatch; retrain against current joint atlas')
    model=model_class()();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
    return model

def decode_local(material,context,width,rng):
    import torch
    model=require_model();n=len(context)
    condition=condition_array(material,context,width)
    if n<WINDOW:condition=np.pad(condition,((0,0),(0,WINDOW-n)),mode='edge')
    z=rng.normal(size=(1,8,WINDOW//4)).astype(np.float32)
    with torch.inference_mode():raw=model.decode(torch.from_numpy(z),torch.from_numpy(condition[None])).numpy()[0,:,:n]
    return np.vstack([np.exp(np.clip(raw[0],-1.8,1.1)),np.clip(raw[1:]/4,-.7,.7)])
