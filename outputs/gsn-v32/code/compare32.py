"""Final paired comparison, panel figures and camera/quality table. No selection by scene or test point."""
from report32 import *
K=['v31','fields','fine','accurate']
def prepare_table(s):
    q=collect(s);src=M/'accurate'/s;new=M/'calibrated'/s
    if q is None or not (src/'integrated.json').exists():return
    raw=pd.DataFrame(read(src/'views.json'))
    small=pd.DataFrame(read(src/'integrated.json')).assign(res='integrated')
    sensor=pd.DataFrame(read(new/'views.json')).assign(res='calibrated')
    d0=pd.DataFrame(read(M/'fine'/s/'views.json'))
    assert raw[['scene','view','res']].equals(d0[['scene','view','res']])
    for col in stats:
        assert abs(raw['v31_'+col]-d0['v31_'+col]).max()<.0004,col
    d=pd.concat([q,raw[q.columns],small[q.columns],sensor[q.columns]],ignore_index=True)
    assert not d.duplicated(['stage','res','view']).any()
    assert np.isfinite(d[stats]).all().all()
    assert d[d.res=='calibrated'].groupby('view').size().eq(4).all()
    assert set(d[d.res=='calibrated'].view)==set(d[d.res=='512'].view)
    return d
def summarize_all(items):
    df=pd.concat(items,ignore_index=True)
    df.to_csv(M/'full_views.csv',index=False)
    records=[]
    for (s,split,group,res),x in df.groupby(['scene','split','group','res']):
        stages=K[:3] if res=='sensor' else K;assert set(x.stage)==set(stages)
        stat=x.groupby('stage')[stats].mean()
        r=dict(scene=s[2:],split=split,group=group,res=res,n=x.view.nunique())
        for k in stages:
            for u in stats:r[k+'_'+u]=stat.loc[k,u]
        if res!='sensor':
            for u in stats:
                r['gain_'+u]=r['accurate_'+u]-r['v31_'+u]
                r['last_'+u]=r['accurate_'+u]-r['fine_'+u]
            pts=x.pivot(index='view',columns='stage',values='psnr')
            r['view_up']=int((pts.accurate>pts.v31).sum());r['last_view_up']=int((pts.accurate>pts.fine).sum())
            for t in ('psnr','ssim'):
                r[t+'_up']=int(r['gain_'+t]>0);r['last_'+t+'_up']=int(r['last_'+t]>0)
        records.append(r)
    v=pd.DataFrame(records)
    v.to_csv(M/'all_stages.csv',index=False)
    ops={k:('sum'if k=='n'or k.endswith('_up')else'mean')for k in v.columns if k not in ('scene','split','group','res')}
    v=v.query("res!='sensor'")
    g=pd.concat([v,v.assign(group='all')]).groupby(['split','group','res']).agg({'scene':'size',**ops}).reset_index()
    g.to_csv(M/'all_summary.csv',index=False)
    totals=g.query("split=='held' and group=='all'")
    print(totals[['res','scene','n','v31_psnr','fields_psnr','fine_psnr','accurate_psnr','v31_ssim','accurate_ssim','psnr_up','last_psnr_up']].round(4).to_string(index=False))
    rows=[]
    for s in sorted(v.scene.unique()):
        r=counts(s);p=read(N/'accurate'/s/'metrics.json')
        rows.append(dict(**r,corrected_train=len(p['train']),final_steps=p['total_steps'],width=p['resolution'][0],height=p['resolution'][1],
          last_sec=p['elapsed'],peak_mib=p['peak_mib'],hi_samples=p['high_n']))
    pd.DataFrame(rows).to_csv(M/'iterations.csv',index=False)
    return g,v,df
def gallery2(scenes,g,df,stage,crop):
    keys=['v31',stage,'sensor']
    tag='TT' if g=='TT'else 'NeRF'
    width=522;height=280 if crop else (300 if g=='TT'else 352)
    gap=10;pad=30;row=height+58;length=3*width+2*gap
    chart=Image.new('RGB',(length+pad*2,162+row*len(scenes)+42),'#0e191d')
    ink=ImageDraw.Draw(chart)
    def t(x,y,text,n=20,color='#edf2ec',bold=False):
        ink.text((x,y),text,font=font(n,bold),fill=color,anchor='lm')
    t(pad,40,'FHGS   /   '+g+'    '+('原像素局部' if crop else '同机位全景'),31,bold=True)
    t(pad,85,'按编号取每景第一张留出照片。数值是当前机位的全图 PSNR 与 SSIM。各列未做锐化、调色或补绘。',19,'#abc2c3')
    for j,text in enumerate(['V31   ·   8,000 步','V32   ·   '+('16,000' if stage=='accurate' else '15,000')+' 步','对应校正照片']):
        t(pad+j*(width+gap),130,text,22,'#74e8c6'if j==1 else '#e0ebe8',True)
    for i,s in enumerate(scenes):
        v=min(C['d_'+s]['held']);d=M/'calibrated'/s
        key='d_'+s;f=df.query("res=='calibrated'and scene==@key and view==@v").set_index('stage')
        y=156+i*row
        for j,k in enumerate(keys):
            x=pad+j*(width+gap);rgb=Image.open(d/f'{v}_{k}.png').convert('RGB')
            caption=s+'    /    相机 '+str(v)+f'    {rgb.width}×{rgb.height}' if k=='sensor'else f"{f.loc[k,'psnr']:.2f} dB     {f.loc[k,'ssim']:.3f} SSIM"
            if crop:
                sx=(rgb.width-width)//2;sy=(rgb.height-height)//2
                rgb=rgb.crop((sx,sy,sx+width,sy+height))
            else:rgb.thumbnail((width,height),Image.Resampling.LANCZOS)
            chart.paste(rgb,(x+(width-rgb.width)//2,y+(height-rgb.height)//2))
            t(x,y+height+24,caption,19,'#74e8c6' if j==1 else '#dae8e7')
    t(pad,chart.height-30,'使用同一镜头、位姿、输出尺寸和同一批留出图。多数机位位于相邻训练帧之间。',18,'#abc2c3')
    chart.save(D/(tag+('_detail' if crop else '_overview')+'.png'))
def one_scene(s,df):
    tag='d_'+s;v=min(C[tag]['held']);d=M/'calibrated'/s
    x=df.query("scene==@tag and res=='calibrated' and view==@v").set_index('stage')
    keys=['v31','fine','accurate','sensor']
    imgs=[Image.open(d/f'{v}_{k}.png').convert('RGB')for k in keys]
    w,h=imgs[0].size
    panel=Image.new('RGB',(2*w+42,2*h+168),'#0d171b')
    pen=ImageDraw.Draw(panel)
    for i,(im,k,step) in enumerate(zip(imgs,keys,['8,000','15,000','16,000','校正照片'])):
        a=14+(14+w)*(i%2);b=18+(h+74)*(i//2)
        caption=s+'    /    '+str(v)+'      '+step+(f'      {w} × {h}'if k=='sensor'else f" 步       {x.loc[k,'psnr']:.2f} dB    SSIM {x.loc[k,'ssim']:.3f}")
        pen.text((a,b+18),caption,font=font(25,True),anchor='lm',fill=('#90ebcc' if i==2 else '#e7eeee'))
        panel.paste(im,(a,b+48))
    panel.save(D/(s+'_compare.png'))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--partial',action='store_true');a.add_argument('--plot',action='store_true');a.add_argument('--stage',default='accurate',choices=['accurate','fine']);args=a.parse_args()
    items=[d for s in sorted(A.index)if(d:=prepare_table(s))is not None]
    assert args.partial or len(items)==12
    if items:
        g,v,df=summarize_all(items)
        if args.plot:
            for group,x in v.groupby('group'):
                sc=sorted(set(x.scene))
                for crop in (False,True):gallery2(sc,group,df,args.stage,crop)
                for s in sc:one_scene(s,df)

