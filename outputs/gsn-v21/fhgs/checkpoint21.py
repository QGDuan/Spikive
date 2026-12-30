"""Optional resumable IDs for the project's GaussianModel.

Install before densification on a *single* pretrained frozen field, after
loading the Gaussian tensors (and optimizer when resuming).
"""
from pathlib import Path
import hashlib,io
import torch
import numpy as np
from lineage import FamilyLedger

def stamp(model):
    # Bind the sidecar to the exact ordered model including frozen feature and synapse rows.
    h=hashlib.sha256()
    for name in ('_xyz','_features_dc','_features_rest','_scaling','_rotation',
                 '_opacity','_snn_sh_weights','_snn_thresholds','_semantic'):
        value=getattr(model,name).detach().contiguous().cpu().numpy()
        h.update(str((name,value.dtype.str,value.shape)).encode())
        h.update(value)
    return h.hexdigest()

def checked(identity,condition):
    if not condition:
        raise ValueError('lineage mismatch: '+identity)

class TrackedField(FamilyLedger):
    """uid is a stable logical neuron, serial identifies each physical Gaussian.

    parent[serial] stores its immediate physical progenitor, even if it was
    pruned. The first N serials are the pretraining source, pointing at self.
    """
    def __init__(self,model,scene,teacher):
        if not scene or not teacher:
            raise ValueError('scene and teacher required')
        if not __debug__:
            raise RuntimeError('enable runtime assertions')
        super().__init__(model)
        self.scene,self.teacher=scene,teacher
        self.serial=self.uid.clone()
        self.parent=self.uid.clone()
        prune=self._prune
        def follow(mask):
            prune(mask)
            self.serial=self.serial[~mask]
        self._prune=follow

    @torch.no_grad()
    def extend(self,source_mask=None,repeat=1,count=0):
        super().extend(source_mask,repeat,count)
        progenitors=self.serial[source_mask].repeat(repeat)
        start=len(self.parent)
        new=torch.arange(start,start+len(progenitors),device=self.uid.device)
        self.serial=torch.cat([self.serial,new])
        self.parent=torch.cat([self.parent,progenitors])

    def save(self,path):
        """Save next to a model checkpoint. Return SHA-256 to include in the checkpoint."""
        self.validate()
        p=Path(path)
        tmp=p.with_suffix(p.suffix+'.writing')
        with tmp.open('wb') as f:
            np.savez_compressed(f,version=1,scene=self.scene,teacher=self.teacher,model=stamp(self.model),
                n=self.n,parent=self.parent.cpu().numpy(),serial=self.serial.cpu().numpy(),
                uid=self.uid.cpu().numpy(),stats=[self.saved,self.proposed,self.appended,self.calls])
        tmp.replace(p)
        return hashlib.sha256(p.read_bytes()).hexdigest()

    @classmethod
    def resume(cls,model,scene,teacher,path,sha256):
        """Check checkpoint binding and topology *before* attaching any hooks."""
        data=Path(path).read_bytes()
        checked('archive',hashlib.sha256(data).hexdigest()==sha256)
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            checked('owner',z['version']==1 and z['scene']==scene and z['teacher']==teacher)
            checked('physical field',z['model']==stamp(model))
            n=int(z['n'])
            uid,serial,parent=z['uid'],z['serial'],z['parent']
            stats=z['stats'].tolist()
        checked('length',len(serial)==len(uid)==model.num_points and n<=len(uid))
        checked('parents',np.array_equal(parent[:n],np.arange(n)) and
                np.all(parent[n:]<np.arange(n,len(parent))) and np.all(parent>=0))
        checked('serial',np.all(serial>=0) and np.all(serial<len(parent)) and
                np.unique(serial).size==len(serial))
        roots=parent.copy()
        while np.any(roots>=n):
            roots=roots[roots]
        checked('roots',np.array_equal(roots[serial],uid) and np.array_equal(np.unique(uid),np.arange(n)))
        device=model._semantic.device
        ix=torch.as_tensor(uid,device=device)
        first=torch.as_tensor(np.unique(uid,return_index=True)[1],device=device)
        features=model._semantic.detach()[first]
        checked('frozen feature',torch.equal(features[ix],model._semantic))
        out=cls(model,scene,teacher)
        out.n,out.uid,out.features=n,ix,features
        out.serial=torch.as_tensor(serial,device=device)
        out.parent=torch.as_tensor(parent,device=device)
        out.saved,out.proposed,out.appended,out.calls=stats
        out.validate()
        return out
