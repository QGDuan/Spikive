"""Lossless lineage for an existing GaussianModel. No other model inputs.

A family is indexed by the physical Gaussian ID on entry, independent of
the mutable array row and of any LIVO source flags. The optimizer is free
to change its geometry/optics. No trainer may alter its frozen feature.
"""
import torch

def protect_last(uid,remove,priority,n):
    """Minimal subset of removals to cancel to cover every original identity.

    Among tied maximizers keep the earliest row. Caller supplies normally
    opacity or a train-only contribution proxy, never a target-camera score.
    """
    assert uid.ndim==1 and uid.shape==remove.shape==priority.shape and remove.dtype==torch.bool
    survivors=torch.zeros(n,dtype=torch.bool,device=uid.device)
    survivors[uid[~remove]]=True
    forgotten=~survivors[uid]
    best=priority.new_full((n,),-torch.inf).scatter_reduce_(0,uid,priority,reduce='amax')
    row=torch.arange(uid.numel(),device=uid.device)
    winner=uid.new_full((n,),len(uid))
    winner.scatter_reduce_(0,uid,torch.where(priority==best[uid],row,len(uid)),reduce='amin')
    protect=forgotten & (row==winner[uid])
    return remove & ~protect

class FamilyLedger:
    """Single field, past the initialization stage of clone/split/prune training."""
    def __init__(self,model):
        if hasattr(model,'_family_ledger'):
            raise RuntimeError('ledger already installed')
        if model._semantic.requires_grad:
            raise RuntimeError('immutable features required')
        self.n=model.num_points
        self.uid=torch.arange(self.n,device=model._semantic.device)
        self.features=model._semantic.detach().clone()
        self.saved=0
        self.proposed=0
        self.appended=0
        self.calls=0
        self.model=model
        self._extend=model._extend_livo_metadata
        self._prune=model.prune_points
        self._update=model.update_semantics
        model._family_ledger=self
        model._extend_livo_metadata=self.extend
        model.prune_points=self.prune
        model.update_semantics=self.deny
        self.validate()

    def deny(self,*a,**kw):
        raise RuntimeError('frozen features, no semantic updates')

    @torch.no_grad()
    def extend(self,source_mask=None,repeat=1,count=0):
        if source_mask is None:
            raise RuntimeError('unattributed births require a new field')
        assert len(source_mask)==len(self.uid) and repeat>=1
        new=self.uid[source_mask].repeat(repeat)
        self._extend(source_mask=source_mask,repeat=repeat,count=count)
        self.uid=torch.cat((self.uid,new))
        self.appended+=len(new)

    @torch.no_grad()
    def prune(self,mask):
        self.validate()
        assert mask.shape==self.uid.shape
        permitted=protect_last(self.uid,mask,self.model.get_opacity[:,0],self.n)
        self.proposed+=int(mask.sum())
        self.saved+=int((mask & ~permitted).sum())
        self.calls+=1
        self._prune(permitted)
        self.uid=self.uid[~permitted]
        self.validate()

    @torch.no_grad()
    def validate(self):
        m=self.model
        assert self.uid.numel()==m.num_points and not m._semantic.requires_grad
        seen=torch.zeros(self.n,dtype=torch.bool,device=self.uid.device)
        seen[self.uid]=True
        assert seen.all() and torch.equal(self.features[self.uid],m._semantic)

