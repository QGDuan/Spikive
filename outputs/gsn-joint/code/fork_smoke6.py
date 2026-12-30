"""Fast state-restoration check on a genuine training setup in an isolated directory."""
from pathlib import Path
import tempfile,sys
d=Path(__file__).resolve().parents[1];s=Path('/dev/shm/gsn6')
with tempfile.TemporaryDirectory(dir=s) as td:
 r=Path(td);(r/'input').symlink_to(d/'input')
 (r/'scan24').symlink_to(s/'inputs/scan24')
 x=(d/'code/input6.py').read_text()
 x=x.replace("ROOT=Path(__file__).resolve().parents[1]","ROOT=Path("+repr(td)+")").replace("CACHE=Path('/dev/shm/gsn6/inputs')","CACHE=ROOT")
 x=x.replace("fork=2999","fork=19").replace("reset_steps==[3000]","reset_steps==[20]").replace("active_sh_degree==2","active_sh_degree==0").replace("2999,3100","19,20").replace("reset_steps=[]","reset_steps=[];tr.densification.opacity_reset_interval=20")
 ns={'__name__':'fixture'};exec(compile(x,'input6-smoke','exec'),ns)
 ns['train']('scan24','steady',22)
 print([p.name for p in (r/'steady/paired').glob('*.csv')])
