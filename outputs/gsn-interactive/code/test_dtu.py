from common import *
from hierarchy import Bank
from test_scene import save_mask
from dtu_scene import build,render
import hashlib
from plyfile import PlyData,PlyElement
def mask(shape,coords):
    a=np.zeros(shape,'u1');cv2.fillPoly(a,[np.array(coords,'i4').reshape(-1,2)],1);return a.astype(bool)
def refs(t,shape):
    if t in (23,43):
        a,b,*_=json.loads((ROOT/'code/scan97.json').read_text())[str(t)]
        lid=np.zeros(shape,'u1')
        cv2.ellipse(lid,*(((487,396),(122,99),13) if t==23 else ((480,467),(122,124),-8)),0,360,1,-1)
        return [lid>0,mask(shape,a),mask(shape,a)|mask(shape,b)]
    if t==1:
        lid=[305,318,322,284,350,256,389,231,421,215,462,204,488,203,507,210,518,229,515,252,493,280,448,318,411,340,375,356,340,364,312,356,302,343]
        top=[302,339,271,248,278,220,298,196,329,167,364,145,395,135,424,132,450,136,462,144,506,211,518,235,512,258,478,296,444,324,394,350,343,363,314,359]
        both=[305,343,312,371,336,404,368,429,404,440,446,432,483,413,514,379,525,339,517,268,495,274,461,315,402,347,354,359]
    else:
        lid=[335,354,348,322,371,297,403,277,449,264,493,265,521,276,552,294,570,321,573,348,558,380,534,402,495,429,448,442,403,440,368,422,344,395]
        top=[336,365,329,310,335,271,361,237,397,218,441,207,482,205,511,212,540,235,558,264,571,335,563,373,536,406,499,428,451,443,401,440,364,419,345,392]
        both=[349,389,352,470,363,511,389,539,425,559,472,559,513,545,548,520,567,492,571,445,564,377,508,419,443,438,390,422]
    return [mask(shape,lid),mask(shape,top),mask(shape,top)|mask(shape,both)]
def export(r,idx,tag):
    c=config(r/'config.json')
    verts=PlyData.read(str(c['workspace']/c['model']))['vertex'].data
    colors=np.clip(np.stack([verts[f'f_dc_{j}'][idx] for j in range(3)],1)*.28209479+.5,0,1)
    a=np.empty(len(idx),dtype=[(k,'f4') for k in 'xyz']+[(k,'u1') for k in ['red','green','blue']]+[('gaussian_id','i4')])
    for k in 'xyz':a[k]=verts[k][idx]
    for j,k in enumerate(['red','green','blue']):a[k]=colors[:,j]*255
    a['gaussian_id']=idx
    P=ROOT/'models'
    PlyData([PlyElement.describe(a,'vertex')]).write(str(P/(tag+'.ply')))
    PlyData([PlyElement.describe(verts[idx].copy(),'vertex')]).write(str(P/(tag+'_full.ply')))
@torch.no_grad()
def run(base):
    rows=[]
    for key,x,y in [('scan97',498,376),('scan24',619,439)]:
        r=base/'scenes'/key;ren=Renderer(r)
        out=ROOT/'figures'/key;out.mkdir(exist_ok=True)
        m=r/'models'
        seed=int(np.load(r/'obs/pick23.npz')['ids'][y,x])
        cand={k:engine(m/(k+'.npz')).click(seed)[0] for k in ['gsn','matched','knn','gsn_check','matched_check','gsn_snn','matched_snn','features','gsn_max','gsn_fixed']}
        can=key=='scan97'
        if can:
            b=Bank(r/'bank.npz')
            for tag,i in zip(['face','single','both'],b.query(seed)):
                cand[tag]=b.ids[i]
                print(tag,i,len(cand[tag]),b.stats[i])
                export(r,cand[tag],'can_'+tag)
            assert not set(b.views)&{1,14,23,43}
            raw,f,t=inputs(ren.c)
            lib=build(base)
            for t in [1,14]:
                ids,*_=render(lib,raw,ren.v[t],1,False)
                np.savez_compressed(r/f'pick{t}.npz',ids=ids)
        else:export(r,cand['gsn'],'window_09')
        for t in ([23,43,1,14] if can else [23,43]):
            im=getimage(r,t);shape=im.shape[:2]
            cv2.imwrite(str(out/f'{t}.jpg'),im[:,:,::-1],[1,97])
            if can:gt=refs(t,shape)
            else:
                arr=json.loads((ROOT/'code/panes.json').read_text())['test'][str(t)]
                gt=[mask(shape,arr[8])]
                adjacent=np.logical_or.reduce([mask(shape,p) for i,p in enumerate(arr) if i!=8])
            for i,a in enumerate(gt):save_mask(out/f'{t}_ref{i}.png',a)
            for k,idx in cand.items():
                a=ren.mask(t,idx)
                save_mask(out/f'{t}_{k}.png',a)
                for i,v in enumerate(gt):
                    rows.append(dict(scene=key,label=['face','single','both'][i] if can else 'window',x=x,y=y,seed=seed,view=t,method=k,n=len(idx),id_sha256=hashlib.sha256(np.sort(idx).astype('<i4').tobytes()).hexdigest(),bleed=int((a&(gt[2]&~gt[1] if can else adjacent)).sum()),**score(a,v)))
            print(key,t,seed,[(z['method'],round(z['iou'],3),z['n']) for z in rows if z['scene']==key and z['view']==t and (z['method']==z['label'] or (z['method'] in ['gsn','gsn_snn','knn','matched'] and z['label'] in ['single','window']))])
        del ren
    csvsave('dtu.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]))
