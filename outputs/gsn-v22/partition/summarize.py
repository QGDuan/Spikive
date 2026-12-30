from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parent
def run():
    output=[]
    for root in [D,D/'local']:
        d=pd.concat([pd.read_csv(p)for p in sorted((root/'metrics').glob('*.csv'))])
        cohort='global'if root==D else 'local'
        assert len(d)==516 and d.alpha_error.max()==0 and d.rgb_error.max()==0 and d.max_uid_l1.max()<1e-5
        for score in ['psnr','ssim','mae']:
            z=d.pivot(index=['scene','teacher','view'],columns='arm',values=score)
            assert z.shape==(172,3) and z.notna().all().all()
            b=z.groupby(level=[0,1]).mean()
            assert len(b)==32
            for m in ['Shared','Partition']:
                t=b[m]-b.D19
                output.append(dict(cohort=cohort,score=score,arm=m,base=b.D19.mean(),result=b[m].mean(),delta=t.mean(),
                  vs_shared=(b[m]-b.Shared).mean(),above=int((t>0).sum()),equal=int((t==0).sum()),lower=int((t<0).sum()),
                  worst=t.min(),best=t.max(),max_uid_l1=d.max_uid_l1.max()))
            b.to_csv(root/(score+'.csv'))
    a=pd.DataFrame(output)
    a.to_csv(D/'summary.csv',index=False)
    print(a.loc[a.score!='mae'].to_string(index=False))
if __name__=='__main__':run()
