"""Recompute the locked release rule using only the banks it actually needs.
Fits consume one teacher at a time. None of the evaluation code is imported."""
from calibrate12 import *
from sparse12 import sparse
def fit_one(sc,t,kind):
    tag=sc+'_'+t
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    c=np.fromfile(R/'learn'/'contrast'/(tag+'.idx'),'<u2')
    n=torch.bincount(gpu(c.astype('i8')),minlength=2048).float()
    n[0]=0
    def read(name):
        dest=(heat if name in ('link24','hsmall','hlarge') else R/'learn')/name
        j=json.loads((dest/(tag+'.json')).read_text())
        assert j['feature']==meta['feature_sha'] and j['idx']==sha(c) and (j['teacher'],j['scene'])==(t,sc)
        a=np.fromfile(dest/(tag+'.aff'),'u1').reshape(2048,2048)
        assert sha(a)==j['W']
        return gpu(a).float()/255
    if t.startswith('sam'):
        P,A,S,L,B,V=map(read,('contrast','assoc','hsmall','link24','hlarge','vote'))
        def agree(x,y):return 2*((x*y)@n)/(((x*x+y*y)@n).clamp_min(1.e-6))
        score=agree(A,B)-agree(P,S)
        ix=torch.argsort(score,stable=True);alpha=torch.empty_like(score)
        alpha[ix]=n[ix].cumsum(0)/n.sum()
        alpha=alpha[:,None]
        scale=(P+L)*(1-alpha)*.5+(A+B)*alpha*.5
        local=(L+P)*.5
        W=(scale+V+local)/3
    else:
        W=(read('explain')+read('agreement'))*.5
    save(kind,tag,c,W,meta,sc,t)
if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'linked'
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    for t in ('dinov3','radio','sam1','sam2'):
        for sc in plan:fit_one(sc,t,name)
    sparse(name)
    for item in (R/'learn'/(name+'8')).glob('*.json'):
        j=json.loads(item.read_text())
        if name!='linked':
            ref=json.loads((R/'learn'/'linked8'/item.name).read_text())
            assert all(j[k]==ref[k] for k in ('idx','W','disabled','original','feature')),item
        print(j['scene'],j['teacher'],j['W'],j['disabled'])
