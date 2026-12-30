"""Regenerate the native SAM grids, isolated from the stimulation masks."""
from pathlib import Path
import os,sys
src=Path(os.environ['OUT15'])/'gsn-v15/feature/frozen15.py'
code=src.read_text().replace('6.3 * 1024**3','5.85 * 1024**3')
assert code!=src.read_text()
env={'__name__':'frozen17','__file__':str(src)}
exec(compile(code,str(src),'exec'),env)
env['here']=Path(__file__).resolve().parent
env['extract'](sys.argv[1],['train'],env['scenes'])
