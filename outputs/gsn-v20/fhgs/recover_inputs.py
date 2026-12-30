"""Restore U16 deltas into fresh volatile storage only."""
import argparse,os,sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'gsn-v16/code'))
from archive16 import restore,SCENES,FIELDS
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('/dev/shm/gsn18/ply'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    for s in SCENES:
        for t in FIELDS:
            item=restore(s,t,args.out)
            print(s,t,item['n'],item['ply_sha'],flush=True)
