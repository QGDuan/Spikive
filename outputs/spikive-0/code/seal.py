"""Create one immutable inventory. This script never overwrites an existing inventory."""
from pathlib import Path
import os,hashlib
root=Path(__file__).resolve().parents[1]
target=root/'evidence.sha256'
paths=sorted(p for p in root.rglob('*') if p.is_file() and p!=target and '__pycache__' not in p.parts)
assert not any(p.is_symlink() or '\n' in str(p) or p.suffix in ('.tmp','.npztmp') for p in paths)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
    for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
buf=''.join(f'{sha(p)}  {p.relative_to(root)}\n'for p in paths)
if target.exists():assert buf==target.read_text()
else:
 with target.open('x')as f:f.write(buf)
print(len(paths),sha(target))
