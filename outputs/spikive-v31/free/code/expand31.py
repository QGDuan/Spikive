"""Replay original data once, then run identical choices on all expanded scenes."""
from train31 import *
from pathlib import Path
import os
def run():
    setup()
    p=U/'work/final'
    if os.environ.get('V31_GRAPH')=='1':
        s='horse'
        check=U/'work/capture'
        process(s,'Spectrum',check)
        original=read(p/f'{s}.json');repeat=read(check/f'{s}.json')
        first=original['models'];second=repeat['models']
        delta=max(abs(first[k]['parameters'][a]-second[k]['parameters'][a])for k in first for a in KEYS)
        match=original['trace']==repeat['trace']
        print('capture parity',delta,match,flush=True)
        assert delta<1.e-7 and match
        save(U/'qa/capture.json',dict(scene=s,trace=match,parameter_delta=delta,
             all_fields_equal=first==second,original_seconds=original['seconds'],capture_seconds=repeat['seconds']))
        t.cuda.empty_cache()
    for s in plan:
        if (p/f'{s}.json').exists():continue
        process(s,'Spectrum',p)
        t.cuda.empty_cache()
if __name__=='__main__':run()
