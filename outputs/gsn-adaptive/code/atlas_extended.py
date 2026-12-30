"""A calibrated photo, three different 3D reconstructions, same pixel and GT. RLE from exact full-size masks."""
from atlas import D,bbox,b64,panel,txt,ft,ink,grey,mint,amber,red,paper
from analysis_extended import *
from io import BytesIO
from PIL import Image,ImageDraw
import time
W=ROOT.parents[1]/'work/interactive/adaptive'
A=ROOT/'atlas'; F=ROOT/'figures'
A.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
KEYS={'old.same':'原版同拍','control.same':'长训对照','guided.same':'语义增密','guided.adaptive':'自适应时间窗','guided.guarded':'新增点终止'}
def one(sc):
    centers={};scores=defaultdict(dict);times=defaultdict(dict)
    for a in ARMS:
        for z in read('results_'+a+'_'+sc+'.csv'):
            if z['direction']!='A'or z['click']!='0':continue
            i,t=int(z['idx']),int(z['view'])
            if a=='old'and z['source']=='True' and z['method']=='same':centers[i]=z
            scores[i,t][a+'.'+z['method']]=z
        for z in read('cpu_'+a+'_'+sc+'.csv'):
            if z['direction']=='A'and z['click']=='0':
                times[int(z['idx'])][a+'.'+z['method']]=[round(float(z['ms']),5),round(float(z['cpu_pct']),1),
                         int(z['delayed']),int(z['blocked']),int(z['second'])]
    for i,z in centers.items():
        src=int(z['src'])
        views=[t for j,t in scores if j==i];assert views[0]==src
        im=Image.new('RGB',(2016,244+322*len(views)+72),paper)
        txt(im,(34,20),f"{sc}   /   {z['name']}",39,ink,1)
        txt(im,(38,88),f"点击机位 {src:02d}     像素 ({z['x']}, {z['y']})     三套重建分别拾取一次，跨视角沿用各自的三维 ID     ·     计分范围为完整画幅",22,grey)
        for j,k in enumerate([None,*KEYS]):
            x=34+j*328
            txt(im,(x,148),KEYS.get(k,'实拍图像'),25,mint if k=='guided.adaptive'else ink,1)
            p=times[i].get(k)
            txt(im,(x,192),f'{p[0]:.3f} ms    ·    单核 {p[1]:.1f}%' if p else ('黄心标记源点击' if not k else '未拾取'),19,grey)
        images=[]
        for j,t in enumerate(views):
            file=f'{sc}_{i}_{t}.npz'
            with np.load(D/file)as f:d={k:f[k]for k in ['rgb','gt','neg','xy']}
            gt=d['gt'];assert tuple(d['xy'])==(int(z['x']),int(z['y']))
            box=bbox(gt|d['neg'],.22,315/219)if sc=='scan97'else bbox(gt,1.25,315/219)
            x0=34;y0=242+322*j
            bytelist=[];codes={};stat={}
            def add(k,mask):
                b=np.flatnonzero(mask.ravel()[1:]!=mask.ravel()[:-1])+1
                if mask.flat[0]:b=np.r_[0,b]
                if mask.flat[-1]:b=np.r_[b,mask.size]
                blob=b64(b.astype('<u4').tobytes())
                if blob not in bytelist:bytelist.append(blob)
                codes[k]=bytelist.index(blob)
            add('gt',gt)
            predictions={}
            for arm in ARMS:
                with np.load(W/'masks'/arm/file)as f:
                    for m in METHODS:
                        k=arm+'.'+m;mask=f[m]
                        q=scores[i,t][k]
                        assert mask.dtype==np.bool_ and int(mask.sum())==int(q['px']) and int((mask&~gt).sum())==int(q['fp']) and int((gt&~mask).sum())==int(q['fn']),(file,k)
                        add(k,mask);predictions[k]=mask
                        stat[k]=[round(float(q['iou']),6),int(q['fp']),int(q['fn']),int(q['n']),int(q['waves']),int(q['seed']),int(q['bleed'])if q['bleed']else None]
            jpeg=BytesIO();Image.fromarray(d['rgb']).save(jpeg,format='JPEG',quality=89)
            images.append(dict(view=t,photo=b64(jpeg.getvalue()),box=list(map(int,box)),layers=codes,blob=bytelist,stat=stat))
            for l,k in enumerate([None,*KEYS]):
                x=x0+328*l;y=y0
                im.paste(panel(d,predictions.get(k),d['xy']if t==src else None,box,(315,219)),(x,y))
                if not k:txt(im,(x,y+230),f'机位 {t:02d}    '+('点击' if src==t else '复投影'),22,grey)
                else:
                    q=stat[k]
                    txt(im,(x,y+227),f'IoU  {q[0]:.4f}',22,mint if k=='guided.adaptive'else ink,1)
                    txt(im,(x,y+263),f'误选 {q[1]:,}    漏选 {q[2]:,}    {q[4]} 拍',17,grey)
        y=im.height-59
        for j,(label,c)in enumerate([('命中',mint),('误选',red),('漏选',amber)]):txt(im,(34+110*j,y),'● '+label,20,c)
        txt(im,(401,y),'局部放大   ·   C++ 热解码含 ID 返回，13 次中位；单核占用为线程 CPU 时间除以墙钟时间，未计渲染和拾取。',19,grey)
        im.save(F/f'{sc}_{i}.jpg',quality=91,subsampling=0)
        (A/f'{sc}_{i}.js').write_text('window.GSNCase('+json.dumps(dict(sc=sc,idx=i,images=images,time=times[i]),separators=(',',':'))+');')
    print(sc,len(centers),len(scores),flush=True)
if __name__=='__main__':
    todo=list(SCENES)if len(sys.argv)==1 or sys.argv[1]=='--watch'else sys.argv[1:]
    while todo:
        for sc in list(todo):
            if not all((M/f'cpu_{a}_{sc}.csv').exists()for a in ARMS):continue
            one(sc)
            todo.remove(sc)
        if todo:
            if '--watch'not in sys.argv:raise RuntimeError(todo)
            time.sleep(4)
