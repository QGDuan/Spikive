"""Supplemental no-transfer comparison with the pre-existing stored R19 diagnostics in V20."""
from pathlib import Path
import pandas as pd,numpy as np
from tables23 import J,MODES,publish
def compare(modes):
    history=pd.read_csv(J.parents[1]/'gsn-v20/fhgs/base_frames.csv')
    ref=history[(history.split=='held')&history.stage.isin(['D19','D19+R19'])]
    assert len(ref)==344
    groups=[]
    keys=['scene','teacher','view']
    cols=['psnr','ssim','mae','edge_mae']
    for mode in modes:
        source=pd.concat([pd.read_csv(p)for p in (J/'measure'/mode).glob('*_sam1.csv')]) if mode!='FrozenShort'else pd.concat(
            [pd.read_csv(p)for p in (J/'measure'/mode).glob('*.csv') if not p.name.endswith('.tv.csv')])
        rows=source[(source.split=='held')&source.arm.isin(['D19','Head23'])]
        for a,b in [('D19','D19'),('Head23','D19+R19')]:
            current=rows[rows.arm==a]
            previous=ref[ref.stage==b]
            pair=current[keys+cols].merge(previous[keys+cols],on=keys,how='left',validate='one_to_one',suffixes=('_new','_old'))
            assert len(pair)==(172 if mode=='FrozenShort'else 12)and pair.notna().all().all()
            for col in cols:pair[col+'_delta']=pair[col+'_new']-pair[col+'_old']
            if a=='D19':
                assert max(pair[col+'_delta'].abs().max()for col in cols)<1.e-5
            else:
                pair.insert(0,'mode',mode)
                groups.append(pair)
    points=pd.concat(groups,ignore_index=True)
    fields=points.drop(columns='view').groupby(['mode','scene','teacher']).mean().reset_index()
    mean=fields.drop(columns=['scene','teacher']).groupby('mode').mean()
    print(mean.round(8).to_string())
    if len(modes)==3:publish(fields,'existing_display.csv')
if __name__=='__main__':
    import sys
    compare(sys.argv[1:]or MODES)

