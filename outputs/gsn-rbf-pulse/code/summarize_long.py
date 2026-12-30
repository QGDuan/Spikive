"""Summarize within-run paired snapshots; preserve distinct scene/click denominators."""
from atlas import *
from collections import defaultdict
def save(name,data):
    with (M/(name+'.csv')).open('w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def aggregate():
    q=defaultdict(list);g=defaultdict(list)
    files=sorted([*M.glob('long_fixed*_*.csv'),*M.glob('long_repeat*_truck_*.csv')])
    for p in files:
        data=rows(p.stem)
        for a in data:
            sc=a['scene'];k=a['method'];version=a['variant'];n=int(a['step'])
            group=('A' if a['source']=='True' else 'B') if sc!='scan97' else a['view']
            modes=[]
            if sc=='scan97':modes=[group,'four']+(['clean'] if group!='14' else [])
            else:
                if a['click']=='0':modes=[group,group+'_'+a['size']]
                modes.append(group+'_five')
            for h in modes:q[sc,n,version,k,h].append(a)
            if a['click']=='0' and k=='relay' and version!='fixed_low':g[('repeat_'+sc if version.startswith('repeat') else sc),int(a['idx']),int(a['view'])].append(a)
    result=[];pairs=[]
    avg=lambda z,h:float(np.mean([float(a[h]) for a in z]))
    for key,z in sorted(q.items()):
        sc,n,v,k,h=key
        m=z[0]
        result.append(dict(scene=sc,step=n,version=v,method=k,group=h,count=len(z),neurons=int(m['neurons']),unique_f=int(m['unique_f']),
            **{s:avg(z,s) for s in ['iou','norm_iou','coverage','psnr','a_scene','a_gt','n']},bleed=sum(int(b['bleed'] or 0) for b in z),FP=sum(int(b['fp']) for b in z),
            FN=sum(int(b['fn']) for b in z),missed=sum(int(b['seed'])<0 for b in z)))
        refname=v.removesuffix('_mass')
        if v in ('fixed_mass','repeat_mass') and (sc,n,refname,k,h) in q:
            ref=q[sc,n,refname,k,h]
            assert [(a['idx'],a['x'],a['y'],a['view']) for a in z]==[(a['idx'],a['x'],a['y'],a['view']) for a in ref]
            d=np.array([float(a['iou'])-float(b['iou']) for a,b in zip(z,ref)])
            pairs.append(dict(scene=sc,step=n,version=v,method=k,group=h,n=len(z),strict_delta=d.mean(),norm_delta=avg(z,'norm_iou')-avg(ref,'norm_iou'),wins=sum(d>0),ties=sum(d==0),losses=sum(d<0),coverage_delta=avg(z,'coverage')-avg(ref,'coverage'),psnr_delta=avg(z,'psnr')-avg(ref,'psnr')))
    save('iteration_summary',result)
    if pairs:save('iteration_pairs',pairs)
    return g,result
def chart(g,sc,idx,view):
    a=g[sc,idx,view]
    sc=sc.removeprefix('repeat_')
    data=dict(np.load(D/f'{sc}_{idx}_{view}.npz'))
    order=sorted({int(x['step']) for x in a})
    versions=sorted({x['variant'] for x in a})
    w=1680;c=len(order)
    nrow=len(versions);h=195+405*nrow
    if c==1:w=1100;h=195+465*nrow
    im=Image.new('RGB',(w,h),paper)
    txt(im,(37,24),f"FHGS  /  {sc}{'  复跑' if a[0]['variant'].startswith('repeat') else ''}   ·   {a[0]['name']}    ·    机位 {view}",37,ink,1)
    txt(im,(37,88),f"点击 ({a[0]['x']}, {a[0]['y']})   ·   每步重建图并重新拾取    ·    选中高斯投影权重之和 ≥ 0.5    ·    绿色命中，红色误选，黄色漏选",21,grey)
    for i,v in enumerate(versions):
        y=150+(465 if c==1 else 405)*i
        txt(im,(37,y),'修复版 FHGS' if v in ('fixed','repeat') else '修复版 + 消除语义损失的整体缩暗梯度',24,mint if i else ink,1)
        for j,s in enumerate(order):
            r=next((x for x in a if x['variant']==v and int(x['step'])==s),None)
            if not r:continue
            d=np.load(D.parent/'long'/v/'visuals'/f'{sc}_{s}_{idx}_{view}.npz')
            dim=(int((w-74)/c)-14,247) if c>1 else (490,300)
            box=bbox(data['gt']|(data['neg'] if sc=='scan97' else False),.45,dim[0]/dim[1])
            x=37+j*(dim[0]+14)
            pos=data['xy'] if view==int(data['src']) else None
            im.paste(panel(data,d['relay'],pos,box,dim),(x,y+54))
            if c==1:
                im.paste(panel(data,d['relay_norm'],pos,box,dim),(550,y+54))
                txt(im,(550,y+365),f"归一化投影   IoU {float(r['norm_iou']):.3f}",23,grey)
            txt(im,(x,y+dim[1]+65),f"{s:,} 步    ·    IoU {float(r['iou']):.3f}",23,ink,1)
            txt(im,(x,y+dim[1]+104),f"覆盖 {float(r['coverage'])*100:.1f}%    ·    {int(r['n']):,} 个激活",19,grey)
    return im
if __name__=='__main__':
    gg,rs=aggregate()
    for k in rs:
        if k['method']=='relay' and k['group'] in ('A','A_five','B','four'):
            print(k['scene'],k['version'],k['step'],k['group'],*[round(k[n],4) for n in ['iou','norm_iou','coverage','psnr']])
    if '--images' in sys.argv:
        (F/'steps').mkdir(exist_ok=True)
        for key in gg:
            chart(gg,*key).save(F/'steps'/('%s_%s_%s.jpg'%key),quality=93,subsampling=0)
