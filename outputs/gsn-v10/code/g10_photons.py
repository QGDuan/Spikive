"""Pack the shared photometric channels, rebuild only adjacency from the RGB parent."""
from g10_store import *
from scipy.spatial import cKDTree

def topology(sc):
    xyz=E.restore(sc,'rgb')[1][:,:3].copy()
    order=morton(xyz);inv=np.argsort(order)
    adj=cKDTree(xyz).query(xyz,k=13,workers=2)[1].astype('u4')
    keep=adj!=np.arange(len(xyz))[:,None]
    keep[:,-1]=keep[:,:-1].sum(1)<12
    adj=adj[keep].reshape(-1,12)
    assert sha(adj)==json.loads((W/f'proof/{sc}_geo.json').read_text())['adj']
    return order,inv,adj

def verify(sc,data,inv):
    z=np.frombuffer(zstd.ZstdDecompressor().decompress(data,max_output_size=30*len(inv)),'u1').reshape(2,15,-1)
    c,surface=np.ascontiguousarray(z[:,:,inv])
    meta=json.loads((W/f'proof/{sc}_geo.json').read_text())
    assert sha(c)==meta['c']and sha(surface)==meta['surface']
    return c,surface
def pack():
    dest=TMP/'store/photons';dest.mkdir(exist_ok=True,parents=True)
    for sc in SC:
        order,inv,adj=topology(sc)
        with np.load(TMP/f'net/{sc}/geo.npz')as a:
            x=np.stack([a['c'],a['surface']])[:,:,order]
            assert np.array_equal(a['adj'],adj)
        data=zstd.ZstdCompressor(level=8,write_checksum=True).compress(x.tobytes())
        verify(sc,data,inv)
        (dest/f'{sc}.zst').write_bytes(data)
        print(sc,len(data),flush=True)
def restore(sc):
    src=W/f'photons/{sc}.zst'
    order,inv,adj=topology(sc)
    c,surface=verify(sc,src.read_bytes(),inv)
    save_npz(TMP/f'net/{sc}/geo.npz',c=c,surface=surface,adj=adj)
if __name__=='__main__':
    if sys.argv[1]=='pack':pack()
    else:
        for sc in SC:restore(sc)
