"""Public four-column tables. Check the archived effects and all new numerical outputs."""
from analysis import pd,np,ARMS,B,J,PAIRS,RENAME,save
def main():
    a=pd.read_csv(J/'summary.csv')
    x=pd.read_csv(J/'effects.csv')
    old=pd.read_csv(B/'effects.csv')
    old=old[old.arm.isin(RENAME)&old.baseline.isin(RENAME)].copy()
    for k in ['arm','baseline']:old[k]=old[k].map(RENAME)
    keys=['arm','baseline','metric','mode','subset','batch']
    ix=x.merge(old,on=keys,validate='one_to_one',suffixes=('','_old'))
    assert len(ix)==len(old)==2016
    for k in ['delta_pp','lo_pp','hi_pp','up','down','ties','scenes','sources']:
        assert np.allclose(ix[k],ix[k+'_old'],atol=1.e-10,rtol=0,equal_nan=True)
    def pct(x):return f'{100*x:.2f}'
    def sig(x):return f'{x:+.2f}'.replace('-','−')
    def table(h,rs):
        return '\n'.join(['| '+' | '.join(map(str,q))+' |'for q in [h,['---']+['---:']*(len(h)-1),*rs]])+'\n'
    split={'all':'全部','original':'原八景','extended':'扩展二十景','large':'大物','medium':'中物','small':'小物','cap':'罐盖','body':'罐身'}
    mode={'cross':'换角','source':'点击原视角'}
    metrics={'iou':'IoU','precision':'精度','recall':'召回'}
    t=['# 四版同点分割对照','[量化总览](overview.png) · [实际分割图](comparison.png) · [复核说明](PROTOCOL.md) · [原始汇总](summary.csv) · [全部差值](effects.csv)','三维只点一次。每次换角都使用相同成员。百分比按重建等权。V0.0-WB 保留上次带掩码联合版的原权重，本次 V0.1-M 从冻结特征直接学习。']
    out=[]
    for md,label in mode.items():
        t.append('## '+label)
        rows=[]
        for subset,name in split.items():
            q=a[(a.batch=='pooled')&(a['mode']==md)&(a.subset==subset)].set_index('arm').loc[list(ARMS)]
            assert q[['scenes','sources','clicks','views']].nunique().eq(1).all()
            m=q.iloc[0]
            for k,metric in metrics.items():
                rows.append([name+' '+metric,int(m.clicks),int(m.views),*map(pct,q[k])])
                out.append(dict(mode=md,subset=subset,metric=k,clicks=int(m.clicks),views=int(m.views),**{nm:100*q.loc[nm,k] for nm in ARMS}))
        t.append(table(['指标，%','单击','投影',*ARMS],rows))
    save(pd.DataFrame(out),J,'scores_pct.csv')
    t.append('## 按原登记的批次复算')
    rows=[]
    for batch,name in [('main','主组'),('confirm','确认组'),('clock','时间组'),('pooled','合并')]:
        q=a[(a.batch==batch)&(a['mode']=='cross')&(a.subset=='all')].set_index('arm').loc[list(ARMS)]
        rows.append([name,int(q.clicks.iloc[0]),int(q.views.iloc[0]),*map(pct,q.iou)])
    t.append(table(['换角 IoU，%','单击','换角',*ARMS],rows))
    t.append('## 配对变化与不确定性')
    t.append('差值按前者减后者计算，单位为百分点。区间按物理来源聚类，重复抽样 10,000 次。有多个重建的同一来源在抽样中一起出现。升降按重建计算。')
    rows=[]; selected=[]
    for k,l in [(3,0),(3,2),(3,1),(2,0),(1,0),(2,1)]:
        for subset,metric,name in [('all','iou','全部 IoU'),('large','recall','大物召回'),('small','precision','小物精度')]:
            r=x[(x.batch=='pooled')&(x['mode']=='cross')&(x.subset==subset)&(x.metric==metric)&(x.arm==ARMS[k])&(x.baseline==ARMS[l])]
            assert len(r)==1
            v=r.iloc[0]
            selected.append(v)
            rows.append([ARMS[k]+' − '+ARMS[l],name,sig(v.delta_pp),f'[{sig(v.lo_pp)}, {sig(v.hi_pp)}]',f'{v.up}/{v.down}/{v.ties}',v.sources])
    save(pd.DataFrame(selected),J,'pairs.csv')
    t.append(table(['版本差','换角指标','差值','95% 区间','升/降/平','来源'],rows))
    t.append('## 盖与身的误选位置')
    t.append('只统计同一相机同时有盖和身独立参照的照片。误入比例先对每张照片计算误选到罐身独占区域的面积占该区域面积之比，再对照片取平均。完整投影和区域像素计数见 [逐角核查](parts.csv)。')
    p=pd.read_csv(J/'parts_summary.csv')
    rows=[]
    for md,label in mode.items():
        q=p[(p['mode']==md)&(p.role=='cap')].set_index('arm').loc[list(ARMS)]
        rows.append([label,int(q.n.iloc[0]),*map(pct,q.body_frac)])
    t.append(table(['盖误入身，%','投影',*ARMS],rows))
    t.append('## 新版相对三组的误差来源')
    t.append('IoU 变化拆成命中和多选两项，单位为百分点。正值代表改善。负的多选贡献表示误选增加。数值按完整精度相加，展示时保留两位小数。')
    p=pd.read_csv(J/'transitions.csv')
    rows=[]
    for b in [ARMS[0],ARMS[2],ARMS[1]]:
        q=p[(p['mode']=='cross')&(p.arm==ARMS[3])&(p.baseline==b)].set_index('subset')
        for s in ['all','large','small','cap','body']:
            v=q.loc[s]
            assert abs(v.tp_pp+v.fp_pp-v.delta_pp)<1.e-8
            rows.append([b,split[s],sig(v.tp_pp),sig(v.fp_pp),sig(v.delta_pp)])
    t.append(table(['相对版本','子集','命中贡献','多选贡献','净变化'],rows))
    t.append('## 原图和记录')
    t.append('同批三维高斯共 465 次初始点击，包含 5 个冻结特征为空的种子。原始命中与预制表不一致的点击仍然按 PLY 计入。分组只用于解释历史回归。')
    t.append('[逐角分割](views.csv) · [逐点结果](points.csv) · [事件记录](events.csv) · [逐重建统计](scene.csv) · [原判定与新命名](PROTOCOL.md) · [监督覆盖](coverage.csv)')
    t.append('![厨房、马与卡车的四版实图](comparison.png)')
    (J/'RESULTS.md').write_text('\n\n'.join(t)+'\n',encoding='utf-8')
    print('Prior intervals match 2016 checks; direct report complete.')
if __name__=='__main__':main()
