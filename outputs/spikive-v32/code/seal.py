"""One immutable digest list for investigation and workbench evidence, except linked release trees and caches."""
from pathlib import Path
import hashlib
T=Path(__file__).resolve().parents[1]
dest=T/'evidence.sha256'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
    for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def include(p):
 if p==dest or p.is_symlink() or not p.is_file():return False
 parts=p.relative_to(T).parts
 return not set(parts).intersection({'work','ray','__pycache__','.git'}) and not str(p).endswith(('.part','.tmp','.partial'))
docs=sorted(p for p in T.rglob('*')if include(p))
assert all('\n' not in str(p) and '\\' not in str(p) for p in docs)
for p in (T/'code').glob('*.py'):compile(p.read_bytes(),str(p),'exec')
for f,expect in [('logs/validation.log','PASS 616'),('logs/extra-final.log','PASS 2 extra'),('qa/project.log','928'),('qa/original-final.log','PASS | 8/8')]:
 assert expect in (T/f).read_text()
text=''.join(f'{digest(f)}  {f.relative_to(T)}\n'for f in docs)
if dest.exists():assert dest.read_text()==text
else:
 with dest.open('x')as out:out.write(text)
print('SHA-256',len(docs),'files',sum(p.stat().st_size for p in docs),'bytes',digest(dest))
