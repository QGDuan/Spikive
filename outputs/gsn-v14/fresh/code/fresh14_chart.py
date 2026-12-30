"""Data visualization from archived pixel-level confusion masks and exact click positions."""
from pathlib import Path
import cairo,csv,json,numpy as np,math,hashlib,sys
from fresh14_sample import ROOT,OUT,MASKS,csvread,sha
W=1520
ROW=256
HEAD=216
H=HEAD+ROW*8+100
surface=cairo.ImageSurface(cairo.FORMAT_RGB24,W,H)
ctx=cairo.Context(surface)
ink='#11323B';muted='#526974';paper='#F1F5F5';white='#FFFFFF';dark='#183640';mint='#9DE7D5'
hit='#59D6BA';extra='#FF985D';miss='#88AAFF';neutral='#304C55'
def color(hex):
    ctx.set_source_rgb(*(int(hex[k:k+2],16)/255 for k in (1,3,5)))
def box(x,y,w,h,col):
    color(col);ctx.rectangle(x,y,w,h);ctx.fill()
def text(x,y,s,size=18,col=ink,bold=False,center=False,maxw=None):
    ctx.select_font_face('Noto Sans CJK SC',0,1 if bold else 0)
    ctx.set_font_size(size);s=str(s)
    width=ctx.text_extents(s)[4];left=x-width/2 if center else x
    assert left>=0 and left+width<=W and (not maxw or width<=maxw),(s,width,maxw)
    ctx.move_to(left,y);color(col);ctx.show_text(s)
def mark(x,y):
    for value,w in [(ink,4.5),(white,2.2)]:
        color(value);ctx.set_line_width(w);ctx.arc(x,y,7,0,math.tau);ctx.stroke()
    color(white);ctx.arc(x,y,1.8,0,math.tau);ctx.fill()
def hist(tag):
    stats=csvread(OUT/f'fresh14_{tag}_views.csv')
    idx={(r['scene'],r['teacher'],int(r['idx'])):r for r in stats if r['source']=='1' and int(r['draw'])==0}
    b=stats
    bounds={(r['scene'],r['teacher'],int(r['idx'])):r for r in b if r['source']=='1'and int(r['draw'])==0}
    data={}
    with np.load(OUT/f'example_masks_{tag}.npz')as z:
        for key in z.files:data[key]=z[key]
    return idx,bounds,data
box(0,0,W,H,paper);box(0,0,W,148,ink)
assert sys.argv[1] in ('sam','other')
sam=sys.argv[1]=='sam'
name='SAM1 与 SAM2' if sam else 'DINOv3 与 RADIO'
text(37,54,name+'   ·   一次点击后，边界收住了吗？',31,white,True)
text(38,102,'八景固定样本    /    每个目标使用预先抽到的第一个像素，同一行按相同比例显示全部选区。',18,'#DCECE8')
for i,(label,col) in enumerate([('正确选中',hit),('误选',extra),('漏选',miss)]):
    x=[1005,1155,1270][i]
    box(x,76,20,20,col)
    text(x+28,93,label,17,white)
mark(1393,86);text(1410,93,'点击',17,white)
te=('sam1','sam1','sam2','sam2')if sam else ('dinov3','dinov3','radio','radio')
labels=['SAM1   /   V13','SAM1   /   V14','SAM2   /   V13','SAM2   /   V14']if sam else ['DINOv3   /   V13','DINOv3   /   V14','RADIO   /   V13','RADIO   /   V14']
left=187;span=328;pw=312;ph=173
text(39,191,'场景与目标',18,muted,True)
for i,label in enumerate(labels):
    text(left+i*span+pw/2,191,label,20,ink,True,True)
histories={t:hist(t)for t in ('V13','V14')}
plan=json.loads((OUT/'fresh14_plan.json').read_text())
assert plan['example_draw']==0
examples=list(plan['preregistered_examples'].items())
for row,(scene,idx)in enumerate(examples):
    panels=[]
    ym=HEAD+row*ROW
    box(22,ym,W-44,ROW-10,white)
    for j,t in enumerate(te):
        tag='V14' if j%2 else 'V13'
        records,bs,d=histories[tag]
        k=(scene,t,idx);r=records[k];b=bs[k]
        bits=d[scene+'_'+t]
        assert sha(bits.tobytes())==b['mask_sha']
        if j==0:
            with np.load(MASKS/f'{scene}_{idx}_{r["src"]}.npz')as gtdata:gt=gtdata['gt']
            full=gt.copy()
            x,y=int(r['x']),int(r['y']);view=int(r['src'])
            assert gt[y,x]
            text(39,ym+48,scene,22,ink,True)
            text(39,ym+87,r['target'],18,ink,True,maxw=143)
            text(39,ym+135,f'视角  {view}',15,muted)
            text(39,ym+164,f'({x}, {y})',15,muted)
            text(39,ym+205,'面积 IoU / 边界 IoU',14,muted)
            text(39,ym+228,'召回率 / 解码 ms',14,muted)
        assert (x,y,view)==tuple(int(r[z])for z in ('x','y','src'))
        m=np.unpackbits(bits,count=gt.size).reshape(gt.shape).astype(bool)
        assert (m&~gt).sum()==int(r['fp']) and (gt&~m).sum()==int(r['fn'])
        full |=m
        panels.append((m,r,b))
    yy,xx=np.where(full)
    x0,x1=xx.min(),xx.max()+1;y0,y1=yy.min(),yy.max()+1
    scale=min((pw-24)/(x1-x0),(ph-24)/(y1-y0))
    xoff=(pw-(x1-x0)*scale)/2;yoff=(ph-(y1-y0)*scale)/2
    # Quantize only a 2-bit confusion class, not a photograph or a rendered image.
    colors=np.array([int(v[1:],16) for v in (dark,miss,extra,hit)],dtype='<u4')
    for j,(m,r,b)in enumerate(panels):
        px=left+span*j;py=ym+10
        box(px,py,pw,ph,dark)
        arr=colors[(gt.astype('u1')+2*m.astype('u1'))[y0:y1,x0:x1]].copy()
        frame=cairo.ImageSurface.create_for_data(arr,cairo.FORMAT_RGB24,arr.shape[1],arr.shape[0])
        ctx.save();ctx.translate(px+xoff,py+yoff);ctx.scale(scale,scale)
        ctx.set_source_surface(frame,0,0);ctx.get_source().set_filter(cairo.FILTER_NEAREST);ctx.paint();ctx.restore()
        mark(px+xoff+(x-x0+.5)*scale,py+yoff+(y-y0+.5)*scale)
        text(px+pw/2,ym+205,f"{100*float(r['iou']):.1f}%    /    {100*float(b['boundary_iou']):.1f}%",16,ink,True,True)
        text(px+pw/2,ym+228,f"{100*float(r['recall']):.1f}%    /    {float(r['ms']):.1f} ms",15,muted,False,True)
text(38,H-63,'每格数字按面积 IoU / 边界 IoU 排列。由同一份三维高斯选集经完整遮挡与透明度合成得到，均为点击相机的投影。',17,ink)
text(38,H-28,'白圈固定大小，圈心对应点击像素。图示仅用于定位错误，主要成绩取 43 个常规目标、每个目标十次点击的严格配对均值。',16,muted)
surface.write_to_png(str(ROOT/('boundary_examples.png'if sam else 'boundary_other.png')))
