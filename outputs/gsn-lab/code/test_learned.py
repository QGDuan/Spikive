from bench import *
from learn_gate import load,x,N
from scipy.special import expit
@torch.no_grad()
def run(base,files):
    driver=setup_device();fn=native()
    model=json.loads((LAB/'metrics/neuron.json').read_text())
    W,B=np.array(model['W']),model['B']
    for test in files:
        rows=[];extra=test!='dtu';src=load(test+'.csv')
        for k in dict.fromkeys(z['scene'] for z in src):
            r=(base.parent/'stop/more' if extra else base/'scenes')/k
            C=FastReadout(k,fn);N[k]=C.n
            if extra:
                R=Renderer(r);a,b=json.loads((r/'meta.json').read_text())['pair']
                if test=='reverse':a,b=b,a
                gt=json.loads((ROOT.parent/'scan24-stop/code/labels'/f'{k}.json').read_text())
                shape=getimage(r,b).shape[:2]
                labels=[mask(shape,coords) for coords in gt[str(b)]]
                anygt=np.logical_or.reduce(labels)
            for z in src:
                if z['scene']!=k or z['method']!=('ray' if extra else 'pulse'):continue
                l,g,c,v,u=map(float,[z[key] for key in ['local','global_n','inside','views','mean']])
                prob=float(expit(np.array(x(z))@W+B))
                guard=(g>3*l and 16*g>N[k] or l==1 and u<.75 or v<3)
                if prob>=.5:
                    if extra:
                        ids=np.flatnonzero(C.predict(int(z['seed']))[0]);assert len(ids)==g
                        y=R.mask(b,ids);t=labels[int(z['idx'])];gi=iou(y,t);gb=int((y&anygt&~t).sum())
                    else:
                        q=next(m for m in src if m['scene']==k and m['view']==z['view'] and m['idx']==z['idx'] and m['method']=='global');gi=float(q['iou']);gb=int(q['bleed'])
                for typ in ['learned','safe']:
                    chooseG=prob>=.5 and (typ=='learned' or not guard)
                    rows.append(dict(scene=k,idx=z['idx'],click=z.get('click',0),view=z['view'],seed=z['seed'],prob=prob,method=typ,global_used=chooseG,iou=gi if chooseG else float(z['iou']),bleed=gb if chooseG else int(z['bleed'])))
        persist(LAB/f'metrics/{test}_learned.csv',rows)
        for m in ['learned','safe']:
            v=[q for q in rows if q['method']==m];print(test,m,len(v),np.mean([t['iou'] for t in v]),sum(t['bleed'] for t in v),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
