"""Rebuild the archival radial inputs without storing any PLY duplicates."""
from data18 import *
import zstandard as zs
D=RAM/'learn/overlap'
for mode in ('U16','pure'):
    for row in read(Z/f'learn/overlap/{mode}.csv'):
        tag=job(row['scene'],row['teacher'])
        x=np.load(D/f'{tag}.npy')
        y=x if mode=='U16' else np.load(D/f'pure/{tag}.npy')
        assert sha(y)==row['values']
        u=y.view('u2') if mode=='U16' else np.bitwise_xor(x.view('u2'),y.view('u2'))
        a=zs.ZstdCompressor(level=3).compress(u)
        (Z/f'models/{tag}_{mode}.zst').write_bytes(a)
        assert sha(zs.ZstdDecompressor().decompress(a))==sha(u)
    print(mode,'verified')
