"""Original RGB crops, full-frame mask checks and measured service telemetry for two additional cases."""
from visualC import *
H=T/'newobjects';S=T/'subjects'
img=pd.read_csv(H/'images.csv').set_index(['scene','view'])
scores=pd.read_csv(S/'views.csv').set_index(['scene','view','arm'])
pred=np.load(S/'projections.npz')
source=js(S/'rays.json')
speed=pd.read_csv(S/'service/hot.csv').query("mode=='V32C'").set_index('scene')
raw=pd.read_csv(H/'references.csv').sort_values(['scene','source','strict'],ascending=[True,False,False])
assert len(raw)==5 and len(scores)==40
canvas=Image.new('RGB',(1916,1370),'#09131e');d=ImageDraw.Draw(canvas)
draw(d,28,39,'补充新物体    /    三脚架与半透明容器',29,white,True)
draw(d,1888,39,'SAM2   ·   V32C      /      2 OBJECTS     5 VIEWS',18,accent,True,'rm')
draw(d,28,84,'左列为源角单点，其他各列为对应机位。局部放大，统计使用全图。每件物体在每个版本只解码一次。',17,sub)
for j,(name,color)in enumerate(zip(['参考','命中','误选','漏分'],['#28c8f7','#1dd4a0','#ff466a','#ffbb2d'])):
    x=1485+101*j;d.ellipse([x,78,x+13,91],fill=color);draw(d,x+20,84,name,17)
X=lambda j:28+234*j
for j,name in enumerate(titles):draw(d,X(j),128,name,19,accent if j==7 else white,True)
for row,(_,r)in enumerate(raw.iterrows()):
    s=r.scene;v=int(r['view']);q=source[s][0];a=speed.loc[s];x,y=int(r.x),int(r.y);v0=q['view']
    get=lambda u:frame(img.loc[s,u]['source'])
    rgb=get(v);h,w=rgb.shape[:2]
    with np.load(H/f'references/{s}_{v}.npz') as f:bits=f[f'{x}_{y}'][int(r.k)]
    unpack=lambda b:np.unpackbits(b,count=w*h).astype(bool).reshape(h,w)
    rf=unpack(bits);assert sha(bits)==r.ref
    top=152+row*229
    d.rectangle((24,top,1892,top+217),fill='#112331')
    detail='源角' if r.source else ('严格对应'if r.strict else '宽角补充')+f'   {r.angle:.2f}°'
    draw(d,34,top+18,f'{r["name"]}    ·    源 {v0} ({q["x"]}, {q["y"]})   →   {v}    ·    {detail}',16,white,True)
    draw(d,1873,top+18,f'V32C    {int(a.fired)} 个高斯     传播 {a.propagate_ms:.2f} ms      HTTP {a.http_ms:.2f} ms      CPU {a.cpu_ms:.2f} ms  ({a.cores*100:.0f}% 单核)',16,accent,False,'rm')
    crop=lambda u,v:(u,v,58)
    plot(canvas,get(v0),X(0),top+37,222,143,(q['x'],q['y']),crop(q['x'],q['y']))
    plot(canvas,mix(rgb,rf),X(1),top+37,222,143,None,crop(x,y))
    draw(d,X(0)+7,top+198,f'命中行 {int(r.seed)}',15,sub)
    draw(d,X(1)+7,top+198,f'参考 {int(rf.sum())} px · 置信 {r.quality:.2f}',15,sub)
    for j,version in enumerate(arms,2):
        b=scores.loc[s,v,version];mask=unpack(pred[b.pred])
        assert (rf&mask).sum()==b.tp and (mask&~rf).sum()==b.fp and (~mask&rf).sum()==b.fn
        plot(canvas,mix(rgb,rf,mask),X(j),top+37,222,143,None,crop(x,y))
        draw(d,X(j)+3,top+198,f'IoU {b.iou:.1%}  P {b.precision:.0%}  R {b.recall:.0%}',15,accent if j==7 else white)
draw(d,28,1330,'P 为查准率，R 为召回率。三脚架三个机位的 V32C 选区贡献均未达到 0.5，统一记为零。时间来自预热后的本地请求。',17,sub)
canvas.save(S/'examples.jpg',quality=93,subsampling=0)
canvas.resize((1150,822),Image.Resampling.LANCZOS).save(T/'qa/subjects-preview.jpg',quality=91)
for s,rr in source.items():print(link(s,rr[0],'V32C'))
