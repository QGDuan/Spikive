"""Rebuild official SAM2.1 dense prompt grid exclusively from its own encoder/decoder."""
import inspect
from pathlib import Path
import prompt8 as p
dest=Path(__file__).resolve().parents[1]
def save(f,rows):
    p._write(dest/'metrics/g10_sam2_masks.csv',rows)
p._write=p.write
p.write=save
src=inspect.getsource(p.generate).replace('5800*','4600*').replace('x.split(40)','x.split(24)')
exec(src,p.__dict__)
p.generate()
