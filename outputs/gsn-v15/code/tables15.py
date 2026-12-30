"""Compact tables, never used to set a weight or route an inference."""
from analyze15 import *
def main():
    train=pd.read_csv(D/'training.csv').set_index(A)
    direct=pd.read_csv(Z/'history/summary15.csv')
    geo=pd.read_csv(D/'optics.csv').set_index(A)
    summary=pd.read_csv(D/'refit.csv')
    lines=[]
    for sc in SCENES:
        for t in FIELDS:
            block=direct.query("group==@sc and split=='fresh' and teacher==@t") if sc not in ('scan97','scan24') else direct[(direct.group=='source_'+sc)&(direct.split=='fresh')&(direct.teacher==t)]
            block=block.set_index('method')
            row=summary.query("camera=='source' and group==@sc and split=='fresh' and teacher==@t and metric=='iou'").iloc[0]
            x=train.loc[sc,t];g=geo.loc[sc,t]
            vals=dict(scene=sc,teacher=t,old=int(x.n0),new=int(x.n),prompts=int(row.n),psnr14=g.U14,psnr_fixed=g.X15,psnr_dense=g.D15,psnr_effect=g.D15-g.X15)
            for method in ('W14','U14','X15','I15','F15','U15g','U15t','U15'):
                for name in ('iou','f2','precision','recall','retains_click'):
                    vals[name+'_'+method]=block.at[method,name]
            vals.update(iou_Xfit=row.Xfit,iou_Ifit=row.Ifit,change=row.U15-row.U14)
            assert abs(vals['iou_U15']-row.U15)<1e-8 and abs(vals['iou_U14']-row.U14)<1e-8
            lines.append(vals)
    save(pd.DataFrame(lines),'scenes32')
    daily=pd.read_csv(D/'causal_pairs.csv')
    base=daily.query("split=='fresh' and source").copy()
    for col,key in [('intervene_W','U15g'),('intervene_gate','U15t')]:
        other='U15t'if key=='U15g'else'U15g'
        base[col]=.5*(base['iou_'+key]-base.iou_F15+base.iou_U15-base['iou_'+other])
    base['net']=base.iou_U15-base.iou_U14
    assert len(base)==1200
    save(base.sort_values('net'),'changes1200')
    k=base.groupby(['scene','name','size'])[['iou_U14','iou_Xfit','iou_Ifit','iou_F15','iou_U15','intervene_W','intervene_gate','net']].mean().sort_values('net')
    assert len(k)==60
    save(k.reset_index(),'targets60')
    print('matched',len(lines),'models',len(k),'unique targets')
if __name__=='__main__':main()
