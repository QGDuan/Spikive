"""Development only. Reproject against sealed, old V20 references, never new ones."""
from ceiling import *
import argparse,time
def measure(split,arms,part,npart,note):
    setup()
    table=[]
    root=G/'large' if split=='legacy' else G
    work=Path('/dev/shm/gsn22')/split
    e=root/'eval'
    cam=js(root/'objects/cameras.json')
    f=pd.read_csv(e/'clicks.csv.gz').query('method=="U20" and inside==1')
    ref=pd.read_csv(e/'reference.csv')
    path=J/f'dev/{split}_{note}_{part}.csv.gz'
    for batch,((s,t),g) in enumerate(f.groupby(['scene','teacher'])):
        if batch%npart!=part:continue
        tag=f'{s}_{t}';file=PLY/s/f'{t}.ply'
        parent=np.load(file.with_suffix('.parent.npy'))
        method={}
        for label in arms:
            target=work/f'out/{tag}_{label}.npz'
            while not target.exists():time.sleep(.5)
            a=np.load(target);c=np.unpackbits(np.load(work/f'contacts/{tag}_{label}.npy'),axis=1,count=parent.max()+1)
            trace=js(work/f'proof/{tag}_{label}.json')['trace']['rec']
            method[label]=[]
            for q,(i,j) in enumerate(zip(a['offsets'],a['offsets'][1:])):
                m=np.zeros(len(parent),'u1');m[a['ids'][i:j]]=1
                contact=c[q,parent]
                assert not np.any(m&~contact)
                method[label].append((m,contact,trace[q]))
        pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
        model=from_ply(file,3)
        bg=torch.zeros(3,device='cuda')
        control={int(r['view']):r['alpha_sha'] for r in read(e/f'fields/{tag}_alpha.csv')}
        with np.load(e/f'fields/{tag}.npz')as old:
            for v,rows in g.groupby('view'):
                vm=camera(next(r for r in cam[s]if r['view']==v))
                with np.load(e/f'references/{s}_{v}.npz')as masks:
                    for r in rows.itertuples():
                        ri=ref[(ref.scene==s)&(ref.view==v)&(ref.x==r.tx)&(ref.y==r.ty)].iloc[0]
                        def unpack(buf):return np.unpackbits(buf,count=r.height*r.width).view(bool)
                        gt=unpack(masks[f'{int(r.tx)}_{int(r.ty)}'][ri.k])
                        prior=unpack(old[f'U20_{r.q}_{v}'])
                        reached=unpack(old[f'contact_U20_{r.q}_{v}'])
                        cover=unpack(old[f'coverage_{v}'])
                        assert gt.sum()==r.ref_area and prior.sum()==r.px
                        keys=[(k,i)for k in arms for i in range(2)]
                        data={}
                        for z in range(0,len(keys),3):
                            batchkeys=keys[z:z+3]
                            values=[method[k][r.q][i]for k,i in batchkeys]
                            while len(values)<3:values.append(values[0])
                            values=torch.as_tensor(np.stack(values,axis=1).astype('f'),device='cuda')
                            out=render(vm,model,pipe,bg,override_color=values)
                            assert sha(out['rend_alpha'][0].cpu().numpy())==control[v]
                            im=out['render'].cpu().numpy().reshape(3,-1)
                            for key,value in zip(batchkeys,im):data[key]=value
                        for k in arms:
                            a=data[k,0]>=.5;c=data[k,1]>=.5
                            tdata=method[k][r.q][2]
                            if k=='U20':
                                assert np.array_equal(prior,a) and np.array_equal(reached,c)
                            assert not (a&~c).any()
                            Gsize=max(1,gt.sum());tp=(a&gt).sum();fp=(a&~gt).sum()
                            added=a&~prior
                            table.append(dict(scene=s,teacher=t,method=k,idx=r.idx,q=r.q,size=r.size,name=r.name,view=v,source=r.source,
                                iou=tp/max(1,(gt|a).sum()),precision=tp/max(a.sum(),1),recall=tp/Gsize,
                                reach=(c&gt).sum()/Gsize,uncovered=(gt&~cover).sum()/Gsize,
                                missed=(gt&cover&~c).sum()/Gsize,rejected=(gt&c&~a).sum()/Gsize,fp=fp,fn=(~a&gt).sum(),tp=tp,
                                delta_tp=(gt&added).sum(),delta_fp=(~gt&added).sum(),new_tp=(gt&added&~reached).sum(),
                                share_new=(gt&added&~reached).sum()/Gsize,
                                contact_precision=(gt&c).sum()/max(c.sum(),1),touched=tdata.get('touched',0),n=tdata['N'],latency=tdata['ms']))
        print(split,tag,flush=True)
    pd.DataFrame(table).to_csv(path,index=False)
def mean(split,npart,note):
    df=pd.concat([pd.read_csv(J/f'dev/{split}_{note}_{p}.csv.gz')for p in range(npart)])
    keys=['scene','teacher','idx','method','q']
    df=df.merge(df[df.source==1][keys+['iou']].rename(columns=dict(iou='src')),on=keys,validate='m:1')
    df['gap']=(df.iou-df.src).abs()
    obj=df[df.source==0].groupby(keys).mean(numeric_only=True).groupby(level=keys[:-1]).mean().reset_index()
    obj.to_csv(J/f'dev/{split}_{note}_objects.csv',index=False)
    a=obj.groupby(['teacher','method']).mean(numeric_only=True).reset_index()
    b=obj.groupby(['idx','scene','method']).mean(numeric_only=True).groupby(level='method').mean()
    b['fraction']=b.missed/(1-b.recall)
    pd.concat([b.reset_index().assign(teacher='all'),a]).to_csv(J/f'dev/{split}_{note}_summary.csv',index=False)
    print(split,len(df))
    print(b[['iou','precision','recall','gap','reach','missed','fraction','share_new','contact_precision','touched']].round(5).to_string())
    if 'U20'in b.index:
        f=pd.read_csv((G/'large' if split=='legacy' else G)/'eval/summary.csv')
        r=f.query('scope=="inside" and size=="all" and teacher=="all" and method=="U20"').iloc[0]
        assert np.isclose(b.loc['U20','iou'],r.iou)
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('split');pa.add_argument('note');pa.add_argument('part',type=int)
    pa.add_argument('npart',type=int);pa.add_argument('arms',nargs='*')
    opt=pa.parse_args()
    with torch.no_grad():
        if opt.part>=0:measure(opt.split,opt.arms,opt.part,opt.npart,opt.note)
        else:mean(opt.split,opt.npart,opt.note)

