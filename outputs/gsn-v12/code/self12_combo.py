"""Unlabeled physical-to-activity consistency. No cross-model weights or test prompts."""
from pathlib import Path
import sys,os,numpy as np,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from self12_diff import tmp
root=Path(__file__).resolve().parents[1]
other=Path(os.environ.get('R12','/dev/shm/gsn12/root'))/'learn'
sha=lambda x:hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def load(sc,t,key,check=None):
    tag=f'{sc}_{t}'
    shelf=other if key in ('contrast','assoc','vote')else tmp
    f=shelf/key/tag
    info=json.loads(f.with_suffix('.json').read_text())
    if check is not None:assert check['feature']==info['feature'] and check['idx']==info['idx']
    assert info['scene']==sc and info['teacher']==t
    W=np.memmap(f.with_suffix('.aff'),mode='r',dtype='u1',shape=(2048,2048))
    assert sha(W)==info['W']
    return info,W.astype('f4')/255
