"""Scale calibrated PINHOLE intrinsics for official unwarped image dimensions.
No image decoding, non-linear rectification, feature reads or inference.
"""
from pathlib import Path
import json
from functools import lru_cache
P=Path(__file__).resolve().parent
@lru_cache(maxsize=8)
def model(s):
 if s not in {'room','kitchen','bonsai','garden','bicycle','stump','Train','Truck'}:raise KeyError(s)
 d=json.loads((P/s/'camera.json').read_text());assert d['camera_model']=='PINHOLE' and d['finished']
 return d
def camera(s,view,*,size=None,group='train'):
 s=s.removeprefix('d_');d=model(s);idx=int(view)
 if group not in ('train','fit_train','original_train','added_train','held','unused')or idx not in d[group]:raise ValueError('not a registered camera of this split')
 v=d['cameras'][str(idx)];W,H=v['size'];w,h=(W,H) if size is None else map(int,size)
 if min(w,h)<=0 or w>W or h>H or abs(h-w*H/W)>1.1:raise ValueError('expected a native, unwarped or uniformly scaled official image')
 fx,fy,cx,cy=v['K']
 return dict(v,size=[w,h],K=[fx*w/W,fy*h/H,cx*w/W,cy*h/H])
def shape_from_known_crc(s,view,*,group='train'):
 s=s.removeprefix('d_')
 if s in ('Truck','Train'):raise ValueError('old T&T images are not official PINHOLE pixels')
 d=model(s);cfg=json.loads((P.parents[1]/'data/calibration.json').read_text())[s]
 if d['cameras'][str(int(view))]['name'] in d['source_only']:raise ValueError('official-only image, use actual downloaded size')
 return camera(s,view,group=group,size=cfg['native'][1:3])
