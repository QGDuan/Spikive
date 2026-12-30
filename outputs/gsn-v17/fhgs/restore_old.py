"""Restore the old 72 projected image grids for evaluation only."""
from pathlib import Path
import os,sys
src=Path(os.environ['OUT15'])/'gsn-v15/feature/frozen15.py'
code=src.read_text().replace('6.3 * 1024**3','5.85 * 1024**3')
mark='store(dest / f"{v}.npz", dict(arrays, grid=final, hw=rgb.shape[:2], view=v))'
assert code.count(mark)==1
code=code.replace(mark,'store(dest / f"{v}.npy", final)')
env={'__name__':'frozen17','__file__':str(src)}
exec(compile(code,str(src),'exec'),env)
env['here']=Path(__file__).resolve().parent
env['extract'](sys.argv[1],['test'],env['scenes'])
