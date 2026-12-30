from pathlib import Path
import hashlib,json,zlib,sys
src=Path(__file__).resolve().parents[1]/'tokens'
data=json.loads((src/'manifest.json').read_text())
dist=Path(sys.argv[1])
out=dist/'context';out.mkdir(exist_ok=True)
for name,m in data.items():
    bs=(src/f'{name}.bin').read_bytes()
    assert hashlib.sha256(bs).hexdigest()==m['sha']
    m['crc']=zlib.crc32(bs)
    m['parts']=[]
    for j,i in enumerate(range(0,len(bs),4<<20)):
        f=f"{name}-{m['sha'][:10]}-{j}.bin"
        (out/f).write_bytes(bs[i:i+(4<<20)]);m['parts'].append(f)
(dist/'tokens.js').write_text('const tokenData='+json.dumps(data,separators=(',',':'))+';\n')
