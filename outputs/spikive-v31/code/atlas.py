"""Result panels from measured camera projections. The visual audit does not use any teacher during decode."""
from pathlib import Path
import sys,os
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T/'judge'));os.chdir(T/'judge')
import common,extra_common,reserve_common
from gallery31 import *
import pandas as pd
RT=T/'metrics'
route=pd.read_csv(RT/'links.csv').set_index(['panel','scene','i'])
speed=pd.read_csv(RT/'hot/cpu.csv').set_index(['panel','scene','mode','q'])
audit=pd.read_csv(RT/'projection/production.csv').set_index(['panel','scene','i','view','mode'])
dest=RT/'atlas'
dest.mkdir(exist_ok=True)
panels={'main':common,'extra':extra_common,'reserve':reserve_common}
metrics={}
for panel,mod in panels.items():
 path=D/(''if panel=='main'else panel)
 metrics[panel]=pd.read_csv(path/'views.csv').set_index(['scene','i','view','arm'])
@lru_cache(4)
def loadset(panel,s):
 home=D/(''if panel=='main'else panel)
 bank={}
 for p in ['masked','current','legacy']:
  with np.load(home/f'eval/{p}/{s}.npz')as f:
   for k in f:bank[k]=f[k]
 with np.load(RT/f'projection/{panel}/{s}.npz')as q:rev=dict(q)
 return bank,rev
def render(items,name,title,sub):
 keys=['W14','V30Stable','V30Observed','V31','V31R','V31C']
 ww,hh,step,gap,pad=260,184,268,9,27
 width=8*(ww+gap)-gap+2*pad;height=165+step*len(items)+56
 def at(j):return pad+j*(ww+gap)
 img=Image.new('RGB',(width,height),back);d=ImageDraw.Draw(img)
 labelat(d,pad,34,'V31    /    '+title,27,True)
 labelat(d,pad,76,sub,17,False,label)
 for j,(text,col)in enumerate([('同角参考','#1fccf5'),('命中','#27cea5'),('漏分','#ffbe2f'),('误选','#f94772')]):
  x=width-508+120*j;d.rounded_rectangle((x,65,x+14,79),radius=4,fill=col);labelat(d,x+22,72,text,17,True)
 d.line((pad,105,width-pad,105),fill='#223c50',width=2)
 for j,h in enumerate(['源图单击','换角 SAM2','W14 有掩码','V30 均衡有掩码','V30 无掩码','V31 无掩码','V31R 单脉冲校正','V31C 条件基线']):
  labelat(d,at(j)+4,136,h,19,True,'#8cdbf7'if j==1 else '#52dcc0'if j>=5 else ink)
 for k,(panel,s,i,v)in enumerate(items):
  home=D/(''if panel=='main'else panel);meta=panels[panel].C
  click=route.loc[panel,s,i];bank,rev=loadset(panel,s)
  u=metrics[panel].loc[s,i,v,'V31']
  y=165+k*step;d.rectangle((pad,y,width-pad,y+step-10),fill=dim)
  sx,sy,sv=int(click.x),int(click.y),int(click['view'])
  tx,ty=int(u.x),int(u.y)
  labelat(d,pad+8,y+16,f'{s}   /   {click["name"]}     ·     源相机 {sv} ({sx}, {sy})     →     相机 {v}     ·     {u.angle:.1f}°     ·     '+('严格同一行'if u.strict else '宽松换角'),16,True)
  q=speed.loc[panel,s,'V31C',i]
  labelat(d,width-pad-10,y+16,f'V31C    射线 {q.ray_ms:.2f} ms    /    传播 {q.propagate_ms:.2f} ms    /    HTTP {q.ms:.1f} ms    /    CPU {q.cores*100:.0f}%（单核计）',15,False,'#a4e2db','rm')
  frame0=lambda p:cv2.cvtColor(cv2.imread(meta[s,p]['source']),cv2.COLOR_BGR2RGB)
  im=frame0(v);h,w=im.shape[:2]
  with np.load(home/f'references/{s}_{v}.npz')as f:r=f[f'{tx}_{ty}'][int(u.k)]
  assert sha(r)==u.ref
  rf=bits(r,w*h).reshape(h,w)
  tile(img,frame0(sv),at(0),y+32,ww,hh,(sx,sy))
  tile(img,blend(im,rf),at(1),y+32,ww,hh,(tx,ty))
  labelat(d,at(0)+8,y+237,f'行号 {int(click.seed)} → {int(click.resolved)}',15,False,label)
  labelat(d,at(1)+8,y+237,f'参考面积 {rf.mean():.2%}',15,False,label)
  for j,key in enumerate(keys,2):
   if key in ('V31R','V31C'):
    row=audit.loc[panel,s,i,v,key];p=rev[f'{key}_{i}_{v}']
    assert sha(p)==row.mask_sha
   else:
    row=metrics[panel].loc[s,i,v,key];p=bank[row['mask']]
    assert sha(p)==row['mask']
   sel=bits(p,w*h).reshape(h,w)
   assert np.count_nonzero(sel&rf)==int(row.tp)
   tile(img,blend(im,rf,sel),at(j),y+32,ww,hh)
   labelat(d,at(j)+5,y+237,f'IoU {row.iou:.1%}    P {row.precision:.1%}    R {row.recall:.1%}',14,True)
 labelat(d,pad,height-31,'P 为精确率，R 为召回率。CPU 包含服务进程和子进程。仅源图输入 3D，第二列点只给同角参考。各列使用自身光学和拾取。V31R 和 V31C 为事后研究。',16,False,label)
 output(img,dest/name)
if __name__=='__main__':
 shots=[]
 for panel,mod in panels.items():
  for s,items in mod.points.items():
   group=[(panel,s,i,b['view'])for i,z in enumerate(items)for b in z['alt']]
   for k in range(0,len(group),5):
    chunk=group[k:k+5];p=f'{panel}-{s}-{k//5+1:02}.jpg'
    render(chunk,p,s+'    ·    '+dict(main='主组',extra='补充组',reserve='探索组')[panel],'同一组单击在不同视角的结果。右上角显示正式工作台对该源点的一次独立热回放计时。')
    for n,(tag,scene,i,v)in enumerate(chunk,1):shots.append(dict(panel=tag,scene=scene,i=i,view=v,image=p,row=n))
  print(panel,len(shots),flush=True)
 assert len(shots)==398;pd.DataFrame(shots).to_csv(dest/'index.csv',index=False)
 render([next((p,s,k,b['view'])for b in panels[p].points[s][k]['alt'])for p,s,k in [('main','d_Horse',0),('main','d_room',1),('main','d_kitchen',1),('main','d_room',3)]],
  'focus.jpg','Horse、room 和 kitchen','铜马与木门改善、红盖小罐串选和电视机漏分。以下四例用于定位问题，整组统计见逐景表。')

