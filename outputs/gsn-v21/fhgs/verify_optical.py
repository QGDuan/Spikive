"""Verify the observed render equivalence and count actual binning allocations."""
import json,argparse
import pandas as pd
from pathlib import Path
from budget_archive import OUT
from audit21 import output
from data15 import sha

def aggregate(prefix,save):
    source=json.loads((OUT/'optical_sources.json').read_text())
    for path,key in source.items():
        assert sha(Path(path).read_bytes())==key
    names=['D19','Protected15','Budget15']+([] if prefix else ['Protected30','Budget30'])
    title='interim' if prefix else 'paired'
    areas=pd.read_csv(OUT/f'{title}_areas.csv')
    rows=[]
    for name in names:
        data=pd.read_csv(OUT/f'{name}_optical.csv')
        meta=areas[areas.arm==name].iloc[0]
        assert len(data)==6 and set(data.view)=={1,13,14,23,37,43} and set(data.arm)=={name}
        assert data.full_rows.eq(meta.n).all() and data.compact_rows.eq(meta.n-meta.rows_below_cutoff).all()
        assert (data.compact_tiles<=data.full_tiles).all()
        for key in ('rgb','alpha','depth','feature','bits'):
            assert data[f'{key}_max'].eq(0).all()
        rows.append(dict(arm=name,views=len(data),removed=meta.rows_below_cutoff,physical=meta.n,
                  full_tiles=data.full_tiles.sum(),remaining_tiles=data.compact_tiles.sum(),
                  tile_reduction=1-data.compact_tiles.sum()/data.full_tiles.sum(),
                  peak_full_binning_mib=data.full_buffer.max()/2**20,
                  peak_compact_binning_mib=data.compact_buffer.max()/2**20,max_abs_error=0.0))
    result=pd.DataFrame(rows)
    output(OUT/f'{title}_optical.csv',result,save)
    print(result.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    aggregate(a.prefix,a.save)
