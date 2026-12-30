"""Verify exact reconstruction of the diagnostic DC-only changes then summarize."""
from data16 import *
import zstandard as zstd
W=Z/'joint'
rows=[];stats=[]
for s in SCENES:
    for t in FIELDS:
        key=job(s,t)
        f=W/'models'/key;log=meta(f)
        src=LIVE/f'{s}/{t}.ply';h,x=ply(src)
        y=np.array(x);d=hashlib.sha256(h);d.update(x)
        assert d.hexdigest()==log['source']
        z=zstd.ZstdDecompressor().decompress(f.with_suffix('.zst').read_bytes())
        delta=np.frombuffer(z,'u1').reshape(3,4,len(y)).transpose(2,0,1).copy().view('<u4')[:,:,0]
        y.view('<u4')[:,6:9]+=delta
        d=hashlib.sha256(h);d.update(y)
        assert d.hexdigest()==log['ply_sha'] and sha(y[:,6:9])==log['dc_sha']
        for table,kind in [(W/f'metrics/{key}.csv','Joint16'),(Z/f'render/metrics/{key}_rgb.csv','U16')]:
            for r in read(table):
                if r['stage']==kind:rows.append(r)
def mean(s,part,kind,k):
    return np.mean([float(x[k])for x in rows if x['scene']==s and x['stage']==kind and x['split']==part])
for s in SCENES+['mean']:
    for part in ['hold','train']:
        e=dict(scene=s,split=part)
        for k in ['psnr','ssim','mae','edge_mae']:
            for g in ['U16','Joint16']:
                e[g+'_'+k]=np.mean([mean(i,part,g,k)for i in SCENES]) if s=='mean'else mean(s,part,g,k)
            e['change_'+k]=e['Joint16_'+k]-e['U16_'+k]
        stats.append(e)
        if part=='hold':print(s,round(e['change_psnr'],6),round(e['change_ssim'],7))
dump(W/'summary.csv',stats)
