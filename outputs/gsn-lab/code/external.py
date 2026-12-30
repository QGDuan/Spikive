from generate import *
from compile_tokens import table,struct,zlib
from context import Context,choose,DATA
from ablate import adapt,sparse
from readout import persist,variant
from test_dtu import mask
from test_scene import setup_device
from native import Fast
EXTRA=['south','train','kitchen','dtu15','dtu23']
def compile_extra(base):
    make(base,EXTRA)
    for k in EXTRA:
        r=base.parent/'stop/more'/k;obs=extra_obs(r)
        buf=struct.pack('<II',obs['conf'].shape[1],len(obs['views']))
        for j,v in enumerate(obs['views']):
            a=dict(np.load(base/'lab'/k/f'grid{v}.npz'))
            buf+=table(a,obs['locations'][j],obs['conf'][j])
        (DATA/f'{k}.bin').write_bytes(zlib.compress(buf))
def circuit(r,topology):
    ev=Evidence(r/'data',topology);p=ev.score('votes')
    w=np.where(p>=.75,p+.14,np.where(p>=.55,.375+.625*(p-.55),0))
    return Fast(sparse(ev,w,adapt(ev,p),0.))
@torch.no_grad()
def extra(base,old,reverse=False):
    driver=setup_device()
    from neural import pick as infer,weights
    models=json.loads((LAB/'metrics/gates.json').read_text())
    cases=list(csv.DictReader(open(old/'metrics/all_clicks.csv',encoding='utf-8-sig')))
    rows=[]
    for k in EXTRA:
        r=base.parent/'stop/more'/k;ren=Renderer(r);Bank=Context(k)
        nets={a:circuit(r,a) for a in ['ray','knn']}
        a,b=json.loads((r/'meta.json').read_text())['pair']
        gt=json.loads((old/'code/labels'/f'{k}.json').read_text())
        if reverse:a,b=b,a
        shape=getimage(r,b).shape[:2]
        labels=[mask(shape,coords) for coords in gt[str(b)]]
        pick=np.load(r/'obs'/f'pick{a}.npz')['ids']
        pts=[z for z in cases if z['scene']==k and z['method']=='fixed12' and int(z['src'])==a and int(z['view'])==b]
        if reverse:
            from bench import clickpoints
            pts=[]
            for ii,poly in enumerate(gt[str(a)]):
                for j,(x,y) in enumerate(clickpoints(mask(pick.shape,poly))):
                    pts.append(dict(seed=int(pick[y,x]),window=ii+1,point=j,x=x,y=y))
        assert len(pts)==5*len(labels),(len(pts),len(labels))
        for z in pts:
            i=int(z['window'])-1;s=int(z['seed']);x=int(z['x']);y=int(z['y'])
            assert int(pick[y,x])==s
            G=Bank.predict(s);gtb=labels[i]
            for kind,net in nets.items():
                loc=variant(s,net)
                out,stats=infer(loc,G,weights(models,'pulse' if kind=='ray' else 'near',k))
                for m,ids in [(kind,loc),(kind+'_gate',out)]:
                    u=ren.mask(b,ids)
                    rows.append(dict(scene=k,name=gt['targets'],idx=i,click=int(z['point']),x=x,y=y,seed=s,src=a,view=b,method=m,**stats,n=len(ids),**score(u,gtb),bleed=int((u&(np.logical_or.reduce(labels)&~gtb)).sum())))
        print(k,len(pts),flush=True)
        persist(LAB/('metrics/final_reverse.csv' if reverse else 'metrics/final_unseen.csv'),rows)
if __name__=='__main__':
    base,old=map(Path,sys.argv[1:3])
    if len(sys.argv)>3 and sys.argv[3]=="reverse":extra(base,old,True)
    elif len(sys.argv)>3:compile_extra(base)
    else:extra(base,old)
