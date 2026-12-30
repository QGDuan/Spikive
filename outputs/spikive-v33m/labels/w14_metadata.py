"""Structural audit. No old mask bits or scores enter the training pipeline."""
from common import *
from collections import Counter
def main():
 plan=read('plan.json')['scenes']
 report=[]
 for s,views in plan.items():
  root=(D/'gsn-v34/full14' if not s.startswith('d_') else F)/'stim/sam2'/s
  for c in views:
   v=c['view'];path=root/f'{v}.npz'
   with np.load(path)as src:
    metadata=src['xy'];h,w=src['shape'].tolist();rgbsha=str(src['rgb']);quality=src['quality'].shape;mw=int(src['w'])
    assert list(c['size'])==[w,h] and rgbsha==c['rgb'],(s,v,rgbsha,c)
    H,W=[int(x*1024/max(h,w)+.5) for x in(h,w)]
    grid=np.stack(np.meshgrid(np.arange(16,W,32),np.arange(16,H,32)),axis=-1).reshape(-1,2).astype('f4')
    assert np.array_equal(metadata,grid/4) and quality==(len(grid),)
    assert mw==round(W/4)
    report.append(dict(scene=s,view=v,h=h,w=w,signal_width=mw,grid_starts=len(grid),candidates_per_point=1,match_rgb=1,allowed_in_new=int(c['allow'])))
 writecsv('w14_metadata.csv',report)
 print(len(report),sum(a['grid_starts']for a in report),max(a['signal_width']for a in report),min(a['signal_width']for a in report))
if __name__=='__main__':main()
