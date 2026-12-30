"""Apply both controls to the extra unseen-camera batch. Same sealed predictions and references."""
from pathlib import Path
import os,sys,subprocess
U=Path(__file__).resolve().parents[1];P=U/'code';Z=U.parent
def generate():
    remap={
      'repick.cjs': [('extended/judge/cameras.json','frontier/judge/cameras.json')],
      'click.py': [("D=Z/'extended' if extra else Z","D=Z/'frontier'"),("Z/('replay14' if extra else 'baseline')","Z/'replay14/frontier'"),
      ("str(D/'code')","str(Z/'extended/code')"),("U/'matched'","U/'novel/matched'"),("code/repick.cjs","code/new_repick.cjs")],
      'compare.py':[("U/'matched'","U/'novel/matched'"),("metrics/paired","novel/paired"),("extended/judge/cameras.json","frontier/judge/cameras.json"),
      ("R=Z/'extended'if extra else Z","R=Z/'frontier'"),("X=Z/'replay14' if","X=Z/'replay14/frontier' if")]}
    for n,edits in remap.items():
        raw=(P/n).read_text()
        for a,b in edits:
            assert a in raw
            raw=raw.replace(a,b)
        (P/('new_'+n)).write_text(raw)
if __name__=='__main__':
    generate()
    for stage in ['', 'at5500','long']:
        os.environ['GSN_CHECKPOINT']=stage
        for suffix in [[],['--w14']]:
            subprocess.run(['taskset','-c','8',sys.executable,'-Bu',P/'new_click.py','--extra',*suffix],check=True)
        subprocess.run([sys.executable,'-Bu',P/'new_compare.py'],check=True)
