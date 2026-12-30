"""Create data-driven comparison sheets and browser probe layers from evaluated 3D ID masks."""
from pathlib import Path
import csv,json,sys,base64
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from io import BytesIO
OUT=Path(__file__).resolve().parents[1]
D=OUT.parents[1]/'work/interactive/rbf/evaluation'
F=OUT/'figures';M=OUT/'metrics'
paper='#0a161e';ink='#e8f2f5';grey='#9eb3bf';mint='#65e7ca';amber='#ffcb73';red='#ff856c'
@lru_cache(maxsize=64)
def ft(n,b=0):return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
def txt(im,xy,text,n=23,c=ink,b=0,anchor='la'):
    ImageDraw.Draw(im).text(xy,str(text),font=ft(n,b),fill=c,anchor=anchor)
def rows(name):return list(csv.DictReader((M/f'{name}.csv').open(encoding='utf-8-sig')))
def bbox(gt,pad=1.,aspect=1.4):
    y,x=np.where(gt);h,w=gt.shape
    a,b=np.ptp(x)+1,np.ptp(y)+1
    width=min(w,max(142,int(max(a,b*aspect)*(1+pad))))
    height=min(h,int(width/aspect))
    width=min(width,int(height*aspect))
    left=int(np.clip((int(x.min())+int(x.max())-width)//2,0,w-width))
    top=int(np.clip((int(y.min())+int(y.max())-height)//2,0,h-height))
    return left,top,left+width,top+height
def panel(d,hyp,click=None,box=None,size=(340,245)):
    gt=d['gt'];raw=d['rgb'].copy()
    def shade(index,c,amount):
        raw[index]=np.rint(raw[index]*(1-amount)+amount*np.array(c)).astype('u1')
    if hyp is not None:
        shade(gt&hyp,(24,238,179),.54)
        shade(~gt&hyp,(255,85,67),.78)
        shade(gt&~hyp,(255,184,52),.72)
    im=Image.fromarray(raw)
    if box is None:box=bbox(gt,1.,size[0]/size[1])
    im=im.crop(box).resize(size,Image.Resampling.LANCZOS)
    if click is not None:
        g=ImageDraw.Draw(im)
        x=(int(click[0])-box[0]+.5)*size[0]/(box[2]-box[0]);y=(int(click[1])-box[1]+.5)*size[1]/(box[3]-box[1])
        for rad,c,width in [(10,'#091725',4),(8,'#ffffff',2),(3,'#ffb32f',-1)]:
            a=(x-rad,y-rad,x+rad,y+rad);g.ellipse(a,outline=c,width=width) if width>0 else g.ellipse(a,fill=c)
    return im
def key(r):return r['scene'],int(r['idx']),int(r['view'])
names={'near':'KNN 同拍','pulse':'原射线同拍','pulse_gate':'原表门控','rbf':'连续突触','focus':'源场抑制','relay':'条件同拍'}
def b64(blob):return base64.b64encode(blob).decode()
def masks(z,keys):return {k:b64(np.flatnonzero(np.diff(z[k].ravel(),prepend=False,append=False)).astype('<u4').tobytes()) for k in keys}
def run():
    (F/'sheets').mkdir(exist_ok=True);(OUT/'atlas').mkdir(exist_ok=True)
    times={(r['scene'],int(r['idx']),r['method']):r for r in rows('cpu') if r['direction']=='A' and int(r['click'])==0}
    methods=[*names,'knn','L2','check','global','carry','single','iso','shuffled','turned','strongRoute','memoryRoute','forceRoute','openRoute']
    raw={k:{key(r):r for r in rows('scores_'+k) if r['direction']=='A' and int(r['click'])==0} for k in methods}
    items=[r for r in raw['relay'].values() if r['source']=='True']
    manifest=[]
    for a in items:
        sc,i,src=key(a);views=[t for s,j,t in raw['relay'] if s==sc and j==i]
        if len(views)==1:views=[src]
        title=a['name'];sht=Image.new('RGB',(1836,238+len(views)*296+74),paper)
        txt(sht,(33,23),'GSN   /   '+sc+'     ·     '+title,37,ink,1)
        txt(sht,(33,84),f"源机位 {src:02d}      点击 ({a['x']}, {a['y']})      高斯 #{a['seed']}      黄心为点击位置     ·     同一批三维 ID 跨视角重投影",21,grey)
        cols=[None,'near','pulse','pulse_gate','focus','relay']
        for n,k in enumerate(cols):
            x=32+n*297
            txt(sht,(x,145),names[k] if k else '实景局部',26,mint if k=='relay' else ink,1)
            p=times.get((sc,i,k))
            txt(sht,(x,190),(f"{float(p['ms']):.3f} ms   ·   单核 {float(p['cpu_pct']):.0f}%" if p else '相机与参考位置'),18,grey)
        pack=[]
        for j,t in enumerate(views):
            file=f'{sc}_{i}_{t}.npz'
            d=dict(np.load(D/file));info=raw['relay'][sc,i,t]
            assert int(d['seed'])==int(a['seed'])
            with np.load(D.parent/'routes'/file) as ref:
                assert np.array_equal(ref['gt'],d['gt']) and np.array_equal(ref['fixedRoute'],d['relay'])
                for name in methods[-4:]:d[name]=ref[name]
            y=234+j*296
            box=bbox(d['gt'],1.08,282/209)
            if sc=='scan97' and np.any(d['neg']):box=bbox(d['gt']|d['neg'],.24,282/209)
            for n,k in enumerate(cols):
                q=panel(d,d[k] if k else None,d['xy'] if t==src else None,box,(282,209));x=32+n*297
                sht.paste(q,(x,y))
                if not k:txt(sht,(x,y+218),f'机位 {t:02d}  '+('·  点击' if t==src else '·  重投影'),20,grey)
                else:
                    rec=raw[k][sc,i,t];io=float(rec['iou'])
                    txt(sht,(x,y+218),f'IoU  {io:.3f}',21,mint if k=='relay' else ink,1)
                    txt(sht,(x,y+250),f"误选 {int(rec['fp']):,}    漏选 {int(rec['fn']):,}",16,grey)
            img=BytesIO();Image.fromarray(d['rgb']).save(img,format='JPEG',quality=87)
            nm=np.load(D/'norm'/file)
            pack.append(dict(t=t,photo=b64(img.getvalue()),box=[int(v) for v in box],m=masks(d,['gt',*methods]),norm=masks(nm,list(names)),
                             score={k:[round(float(raw[k][sc,i,t]['iou']),5),int(raw[k][sc,i,t]['fp']),int(raw[k][sc,i,t]['fn']),int(raw[k][sc,i,t]['n']),int(raw[k][sc,i,t]['waves'] or 0)] for k in methods}))
        y=sht.height-62
        for j,(label,c) in enumerate([('命中',mint),('误选',red),('漏选',amber)]):txt(sht,(32+107*j,y),'● '+label,19,c)
        txt(sht,(377,y),'局部放大图   ·   数值按全图计算   ·   单线程热解码，13 次中位数，计入 ID 返回，未计渲染   ·   单核为线程 CPU 时间除以墙钟时间',18,grey)
        sht.save(F/'sheets'/f'{sc}_{i}.jpg',quality=92,subsampling=0)
        (OUT/'atlas'/f'{sc}_{i}.js').write_text('window.GSNCase('+json.dumps(dict(sc=sc,i=i,images=pack),separators=(',',':'))+');')
        manifest.append(dict(sc=sc,i=i,name=title,size=a['size'],s=int(a['seed']),x=int(a['x']),y=int(a['y']),src=src,
                          views=views,time={m:[round(float(times[sc,i,m]['ms']),4),round(float(times[sc,i,m]['cpu_pct']),1)] for m in names}))
    (OUT/'atlas/cases.json').write_text(json.dumps(manifest,ensure_ascii=False))
    print('case sheets',len(manifest))
def intervention():
    z=dict(np.load(D/'horse_interventions.npz'));im=Image.new('RGB',(1600,605),paper)
    txt(im,(36,18),'一次提前发放，铭牌选区从 43 个高斯扩到 1,400 个',39,ink,1)
    txt(im,(36,84),'horse   /   机位 68    ·    点击 (517, 286)    ·    仅将 37635 → 5529 从弱边改为强边，其余权重不变',23,grey)
    mask=z['gt']|z['oldpack_e1'];b=bbox(mask,.30,490/324)
    for j,(k,label) in enumerate([(None,'原始点击'),('oldpack_none','原同拍   ·   IoU 0.805'),('oldpack_e1','提前一拍   ·   IoU 0.021')]):
        x=36+516*j
        im.paste(panel(z,None if not k else z[k],z['xy'] if not k else None,b,(490,324)),(x,142))
        txt(im,(x,482),label,26,[ink,mint,red][j],1)
    txt(im,(36,548),'5529 在第 5 拍提前与 10075 同步，两路弱输入共同打开 6 个新接收点。绿色为命中，红色为误选，黄色为漏选。',22,grey)
    im.save(F/'causal.png')
if __name__=='__main__':intervention();run()
