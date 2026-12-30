"""Archive labels in Morton order. Round trip is exact, including dictionary bitsets and ID order."""
from g10_common import *
import zstandard as zstd
def morton(xyz):
    # Same spatial ordering as w10base, without a dependency on the web package.
    lo,hi=np.percentile(xyz,[.2,99.8],axis=0)
    x=(np.clip((xyz-lo)/(hi-lo),0.,1.)*(2**20-1)).astype('uint64')
    interleaved=np.zeros(len(x),'uint64')
    for bit in range(20):
        for axis in range(3):
            interleaved|=((x[:,axis]>>bit)&1)<<(3*bit+axis)
    return np.argsort(interleaved,kind='stable').astype('u4')


def payload(a):
    h=hashlib.sha256()
    for key in sorted(a):
        ar=np.ascontiguousarray(a[key])
        h.update(repr((key,ar.shape,ar.dtype.str)).encode())
        h.update(ar)
    return h.hexdigest()
def load_npz(path):
    with np.load(path,allow_pickle=False)as data:return {k:data[k]for k in data.files}
def unpack(data,inv,digest):
    raw=zstd.ZstdDecompressor().decompress(data,max_output_size=160*2**20)
    params=load_npz(io.BytesIO(raw))
    params['label']=np.ascontiguousarray(params['label'][:,inv])
    assert payload(params)==digest
    return params

def pack(kind):
    dest=TMP/f'store/{kind}';dest.mkdir(exist_ok=True,parents=True)
    records=[]
    for sc in SC:
        order=morton(E.restore(sc,'rgb')[1][:,:3]);inv=np.argsort(order)
        for t in T:
            branch='local' if t in ('sam1','sam2') else kind
            src=TMP/f'net/{sc}'/(t+'.npz' if branch=='local'else t+'_'+kind+'.npz')
            wait(src)
            a=load_npz(src)
            sig=payload(a)
            a['label']=np.ascontiguousarray(a['label'][:,order])
            buf=io.BytesIO();np.savez(buf,**a)
            compressed=zstd.ZstdCompressor(level=8,write_checksum=True).compress(buf.getvalue())
            unpack(compressed,inv,sig)
            (dest/f'{sc}_{t}.zst').write_bytes(compressed)
            records.append(dict(scene=sc,teacher=t,kind=branch,digest=sig,order=sha(order),archive=sha(compressed),size=len(compressed)))
        print(sc,sum(r['size']for r in records),flush=True)
    write(dest/'manifest.csv',records)

def restore():
    src=W/'dictionaries'
    rows=read(src/'manifest.csv')
    assert len(rows)==32
    for sc in SC:
        order=morton(E.restore(sc,'rgb')[1][:,:3]);inv=np.argsort(order)
        for t in T:
            r=next(r for r in rows if r['scene']==sc and r['teacher']==t)
            data=(src/f'{sc}_{t}.zst').read_bytes()
            assert sha(data)==r['archive']and sha(order)==r['order']
            a=unpack(data,inv,r['digest'])
            name=t if r['kind']=='local' else t+'_'+r['kind']
            folder=TMP/f'net/{sc}'
            save_npz(folder/(name+'.npz'),**a)
        print(sc,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='pack':pack(sys.argv[2])
    elif sys.argv[1]=='restore':restore()
    else:raise ValueError(sys.argv)
