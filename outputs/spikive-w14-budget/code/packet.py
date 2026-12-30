from settings import *
import zlib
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
