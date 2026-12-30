"""Reuse the identical Pair20 projector and count audit, changing only the experiment name and path."""
from pathlib import Path
import sys
J=Path(__file__).resolve().parent
assert sys.argv[1]in ('maps','compare')
f=J.parent/f'pair/{sys.argv[1]}.py'
exec(compile(f.read_text().replace('Pair20','Reach20'),str(f),'exec'))

