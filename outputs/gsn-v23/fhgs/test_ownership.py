"""Fault injection is restricted to private copies of one geometry artifact; never inside archives."""
from pathlib import Path
from unittest.mock import patch
import tempfile,json,copy,os
import numpy as np
from archive23 import J,R,load,paths
from export23 import source
import archive23
def run():
    s,t,k='scan97','sam1','FrozenShort'
    ref=source(s,t);src=paths(s,t,k)
    old=json.loads(src.with_suffix('.json').read_text())
    payload=src.with_suffix('.zst').read_bytes()
    test=[]
    with tempfile.TemporaryDirectory(dir=R/'tmp')as stage:
        mock=Path(stage)/'input'
        with patch.object(archive23,'paths',lambda *args:mock):
            def challenge(label,route=t,block=payload,meta=None,raw=ref):
                mock.with_suffix('.zst').write_bytes(block)
                mock.with_suffix('.json').write_text(json.dumps(old if meta is None else meta))
                try:
                    load(s,route,k,raw)
                    valid=True
                except AssertionError:valid=False
                assert valid==(label=='control'),label
                test.append(dict(fault=label,accepted=valid))
            challenge('control')
            challenge('declared_teacher',route='radio')
            challenge('damaged_difference',block=bytes([payload[0]^1])+payload[1:])
            for key in ['u16_index','parent_sha','feature_sha','ply_sha','d19','geometry_sha']:
                meta=copy.deepcopy(old);meta['export'][key]='0'*64
                challenge(key,meta=meta)
            h,x,p=ref
            swapped=source(s,'sam2')
            challenge('source_from_other_teacher',raw=swapped)
            altered=p.copy();altered[0]^=1
            challenge('altered_ancestor',raw=(h,x,altered))
            altered=x.copy();altered[0,61]+=1.
            challenge('altered_feature',raw=(h,altered,p))
    print(json.dumps(test,indent=1))
if __name__=='__main__':run()

