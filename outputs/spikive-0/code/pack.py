from base import *
import zlib
def config():
 return json.loads((S/'boot33.js').read_text().splitlines()[0].split('=',1)[1].strip().rstrip(';'))
def pack(s,fields):
 rawdata=bytearray();has={};maps={}
 for name,a in fields.items():
    x=np.ascontiguousarray(a)
    has[name]=sha(x);size=x.dtype.itemsize
    maps[name]=[len(rawdata),x.dtype.str,x.size,size>1]
    rawdata.extend(x.view('u1').reshape(-1,size).T.tobytes())
 buf=zlib.compress(rawdata,1);rawlen=len(rawdata);del rawdata
 h=sha(buf);folder=S/'joint01';folder.mkdir(exist_ok=True)
 parts=[];block=8388608
 for i in range(0,len(buf),block):
    name=f'{s}-{h[:20]}-{i//block}.bin';p=folder/name
    if p.is_file():assert p.read_bytes()==buf[i:i+block]
    else:
        t=p.with_suffix('.tmp');t.write_bytes(buf[i:i+block]);t.replace(p)
    parts.append(name)
 return dict(sha=h,kind='deflate',parts=parts,map=maps,raw=rawlen,packed=len(buf),fields=has)
def common(s):
 p=N/f'physical/{s}.json'
 # Always emit the physical shards into the chosen staging directory.
 d=inputdata(s);m=config()['w14'][s]
 assert sha(d['f'])==m['fSha'] and sha(d['xyz'])==m['xyzSha']
 record=pack(s,{k:d[k]for k in ('xyz','adj','f')})
 save(p,record)
 print(s,record['packed'],flush=True)
 return record
def network(s,variant,origin='fit'):
 assert variant=='U'
 f=N/f'{origin}/{variant}/{s}.json'
 z=read(f);rawinfo=read(raw(s)/'base.json')
 shape=config()['surfaces'].get(s)
 cpath=E/('init' if variant=='U' else 'with-mask')/s
 codes=np.fromfile(cpath/'codes.u16','u2')
 W=np.fromfile(E/f'{origin}/{variant}/{s}/W.u8','u1')
 assert len(codes)==rawinfo['n']==z['n'] and len(W)==2048**2 and sha(W)==z['W'] and sha(codes)==z['codes']
 rec=pack(s,dict(codes=codes,W=W,temporal=np.array(z['weights'],'f8'),end14=np.array(z['read14'],'f8'),beta01=np.array(z['beta01'],'f8')))
 assert z['wfeature_sha']==rawinfo['f'] and rawinfo['read14']==z['read14']
 rec.update(scene=s,version='v0.1',mode='joint01',n=z['n'],graphSha=rec['sha'],featureSha=rawinfo['f'],xyzSha=rawinfo['xyz'],geometrySha=shape['geometrySha']if shape else None)
 if shape:
    rec['shared']=common(s);rec['packedNet']=rec['packed'];rec['packed']+=rec['shared']['packed']
 return rec
def assemble():
    # Reuse the released tensor format but emit just this branch's manifest.
    records={}
    for s in scenes:
        records[s]=network(s,'U')
        save(N/f'net/U/{s}.json', records[s])
    path=S/'joint01.js'
    tmp=path.with_suffix('.partial')
    tmp.write_text('const Joint01='+json.dumps({'v0.1':records},separators=(',',':'))+';\n')
    tmp.replace(path)

if __name__=='__main__':
    assemble()
