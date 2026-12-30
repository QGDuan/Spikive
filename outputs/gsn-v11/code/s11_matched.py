"""Matched no-hidden-layer ablation. Same ridge fraction, subtraction and row quantization as release."""
from s11_data import *
from s11_fit import stats
from s11_up import source_up
from s11_mlp import H
out=R/'models/semmatched'
def run():
    out.mkdir(parents=True,exist_ok=True);proof=[]
    for s in SC:
        ids,V=radio(s)
        for t in [*TE,'radio']:
            x=source_up(s)[0]if t=='sam1'else field(s,t)
            valid=(ids>0)&np.any(x,1)
            gram,cross=stats(x,ids,V,valid)
            D=gram.diagonal()[1:].copy()
            gram[1:,1:]+=np.diag(D.clip(1e-12))*(H+32)/1536.
            W=np.linalg.solve(gram,cross)
            c=unit(cross[0])
            head=pack(W-np.outer(W@c,c))
            (out/f'{s}-{t}.bin').write_bytes(head)
            proof.append(dict(scene=s,teacher=t,n=len(ids),valid=int(valid.sum()),penalty=(H+32)/1536,sha=sha(head)))
    csvout('matched_lineage',proof)
if __name__=='__main__':run()
