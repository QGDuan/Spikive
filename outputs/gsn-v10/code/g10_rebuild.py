"""Validate recovery of every graph from the release archive in an empty scratch directory."""
import g10_store as banks,g10_photons as light,g10 as runtime
from g10_common import *
def main():
    rows=[]
    with tempfile.TemporaryDirectory()as td:
        dst=Path(td)
        banks.TMP=light.TMP=runtime.TMP=dst
        banks.restore()
        for sc in SC:
            light.restore(sc)
            for t in T:
                proof=json.loads((W/f'proof/{sc}_{t}_release.json').read_text())
                buf,win,off,quality,graph,relay,c,surface=runtime.unpack(sc,t,proof['branch'])
                row=dict(scene=sc,teacher=t,dictionary=sha(buf),winners=sha(win),local=sha(graph),relay=sha(relay),
                         visibility=sha(c),surface=sha(surface))
                assert all(proof[k]==v for k,v in row.items())
                rows.append(row)
            print(sc,'checked',flush=True)
    assert len(rows)==32
    write(MET/'g10_rebuild.csv',rows)
if __name__=='__main__':main()
