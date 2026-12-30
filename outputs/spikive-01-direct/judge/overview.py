"""Fixed scales for a compact readout of the same four-arm data."""
import os,sys
from pathlib import Path
import numpy as np
import matplotlib as mp
mp.use('Agg')
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from analysis import pd,ARMS,J,M
def main():
    preview='--preview' in sys.argv
    d=(J/'baseline') if preview else J
    dest=M/'work'if preview else J
    if '--out'in sys.argv:dest=Path(sys.argv[sys.argv.index('--out')+1])
    q=pd.read_csv(d/'summary.csv')
    a=q[q.batch=='pooled'].set_index(['mode','subset','arm'])
    colors=['#3C6594','#197A73','#885C99','#B75027']
    ink='#142E49';sub='#475D6C';light='#D8E2E8'
    prefix='/usr/share/fonts/opentype/noto/NotoSansCJK-'
    regular=FontProperties(fname=prefix+'Regular.ttc')
    bold=FontProperties(fname=prefix+'Bold.ttc')
    fig=plt.figure(figsize=(16,10.2),facecolor='#f7f9fc')
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1600);ax.set_ylim(1020,0);ax.set_axis_off()
    def label(x,y,s,size=12,weight=False,c=ink,ha='left'):
        ax.text(x,y,s,fontproperties=bold if weight else regular,fontsize=size,ha=ha,va='center',color=c)
    def box(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,edgecolor='none',facecolor=c))
    label(48,49,'单点三维分割   /   同一组高斯的四版复测',21,True)
    label(1550,49,'SAM2.1 Large    ·    28 个重建    /    19 个物理来源',12.8,True,sub,'right')
    label(48,92,'465 次单击，781 次换角。固定三维成员，与对应照片的 SAM2 掩码比较。均值按重建等权。条形表示 0 至 100%。',13,False,sub)
    left=415;step=285
    label(49,154,'指标',13,True)
    label(345,154,'单击次数',12.5,True,sub,'right')
    arms=ARMS[:3]if preview else ARMS
    for k,arm in enumerate(arms):
        x=left+k*step;box(x,143,6,22,colors[k])
        label(x+17,154,arm,14,True,colors[k])
    rows=[('换角 IoU','all','iou'),('原视角 IoU','all','iou'),('大物召回','large','recall'),('小物精度','small','precision'),('大物 IoU','large','iou'),('中物 IoU','medium','iou'),('小物 IoU','small','iou'),('原八景 IoU','original','iou'),('扩展二十景 IoU','extended','iou'),('厨房罐盖 IoU','cap','iou'),('厨房罐身 IoU','body','iou')]
    for i,(name,s,m)in enumerate(rows):
        y=211+i*49
        if i%2==0:box(32,y-23,1534,46,'#E9F0F6')
        label(49,y,name,13,True)
        mode='source'if i==1 else'cross'
        label(345,y,str(int(a.loc[(mode,s,arms[0]),'clicks'])),12,False,sub,'right')
        for k,arm in enumerate(arms):
            x=left+k*step
            v=a.loc[(mode,s,arm),m]
            assert 0<=v<=1
            box(x,y-5,153,10,light);box(x,y-5,153*v,10,colors[k])
            label(x+240,y,f'{100*v:.2f}%',12.3,True,ink,'right')
    label(47,779,'V0.1-M 换角 IoU 的配对差值',15,True)
    label(504,779,'单位为百分点。括号内为按物理来源成组重采样的 95% 区间。',12,False,sub)
    if not preview:
        e=pd.read_csv(J/'effects.csv')
        pairs=e.query("batch=='pooled' and mode=='cross' and subset=='all' and metric=='iou' and arm=='V0.1-M'").set_index('baseline')
        for i,b in enumerate(ARMS[:3]):
            x=45+515*i
            r=pairs.loc[b]
            box(x,807,484,98,'#FFFFFF')
            label(x+19,831,'相对 '+b,12.3,True,colors[i])
            label(x+19,875,f'{r.delta_pp:+.2f}',18.6,True)
            label(x+145,874,f'[{r.lo_pp:+.2f}, {r.hi_pp:+.2f}]',12.3)
            label(x+457,874,f'{r.up} 升  {r.down} 降  {r.ties} 平',10.6,False,sub,'right')
    label(48,945,'换角首先在每次点击内平均，再在重建内平均。升降按重建计数。厨房罐盖和罐身来自同一物体，包含重复观察。',11.7,False,sub)
    label(48,979,'本次采用历史回归点，测量与二维教师的分割一致性。V0.0-WB 的原权重保持不变，新 V0.1-M 直接学习高斯间的联系。',11.7,False,sub)
    fig.savefig(dest/'overview.png',dpi=int(os.environ.get('FIG_DPI',140)))
if __name__=='__main__':main()
