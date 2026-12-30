"""Recover one field per temporary directory, without writing any historical archive."""
import argparse,base64,re,tempfile,shutil
from reconstruct20 import *
import reconstruct20 as replay
import fit19
sys.path.insert(0,str(D.parents[1]/'gsn-v16/code'))
from archive16 import restore
sys.path.pop(0)

def plyhash(h,x):
    a=hashlib.sha256(h);a.update(x)
    return a.hexdigest()

def array(m,origin,base):
    h,x=base
    ix=origin.cpu().numpy().astype('i4')
    x=matrix(x[ix],m)
    h=re.sub(b'element vertex [0-9]+',b'element vertex '+str(len(ix)).encode(),h)
    assert np.isfinite(x).all()
    return h,x,ix

def record(s,t,variant,h,x,ix,parents):
    return dict(scene=s,teacher=t,variant=variant,n=len(x),ply_sha=plyhash(h,x),feature_sha=sha(x[:,61:93]),
          u16_ids=sha(ix),root_ids=sha(parents[ix]),root_count=len(np.unique(parents[ix])))

def export_arrays(s,t,stage,dest,h,x,ix,roots):
    dst=Path(dest)
    if any((dst/s).glob(t+'.*')):raise FileExistsError(dst/s/t)
    info=save(dst,s,t,h,x,roots[ix],dict(arm=stage,u16_index=sha(ix)))
    np.save(dst/s/(t+'.u16.npy'),ix)
    assert info['ply_sha']==plyhash(h,x)
    return info

def setup_one(s,t,td):
    fit19.SHARED=Path(td)
    replay.U16=Path(td)/'ply'
    restore(s,t,replay.U16)
    p=replay.U16/s/f'{t}.ply'
    return ply(p),np.load(p.with_suffix('.parent.npy'))

def pack_native():
    fielddir=R/'native30'
    target=D/'native'
    target.mkdir(exist_ok=True)
    s,t=SCENES[0],FIELDS[0]
    f=fielddir/'ply'/s/(t+'.ply')
    h,y=ply(f)
    ix=np.load(f.with_suffix('.parent.npy'))
    info=json.loads((fielddir/f'{job(s,t)}.json').read_text())
    assert info['steps']==TOTAL and info['final_feature']==sha(y[:,61:93])
    assert info['export']['ply_sha']==plyhash(h,y) and info['parent']==sha(ix)
    with tempfile.TemporaryDirectory()as td:
        (hdr,base),root=setup_one(s,t,td)
        assert np.array_equal(base[ix,61:].view('u4'),y[:,61:].view('u4'))
        cols=np.r_[0:3,6:61]
        assert np.array_equal(base[ix,3:6].view('u4'),y[:,3:6].view('u4'))
        raw=np.ascontiguousarray(y[:,cols].T).view('u1').reshape(len(cols),len(y),4).transpose(0,2,1)
        packed=zstd.ZstdCompressor(level=9).compress(ix.tobytes()+raw.tobytes())
        arch=dict(sha=sha(packed),cols=cols.tolist(),header=base64.b64encode(h).decode(),
             **record(s,t,'Native30',h,y,ix,root))
        assert len(packed)<100*1024**2
        (target/'scan97_sam1.zst').write_bytes(packed)
        (target/'archive.json').write_text(json.dumps(arch,indent=1))
        for ext in ['.csv','.json']:
            shutil.copyfile(fielddir/(job(s,t)+ext),target/(job(s,t)+ext))
        print('Packed',len(packed),'bytes',arch['ply_sha'])

def native(s,t,base,root):
    target=D/'native'
    a=json.loads((target/'archive.json').read_text())
    assert s==a['scene'] and t==a['teacher']
    blob=(target/f'{job(s,t)}.zst').read_bytes()
    assert sha(blob)==a['sha']
    raw=zstd.ZstdDecompressor().decompress(blob);n=a['n'];cols=a['cols']
    ix=np.frombuffer(raw,dtype='<i4',count=n)
    v=np.frombuffer(raw,offset=4*n,dtype='u1').reshape(len(cols),4,n)
    x=base[1][ix]
    x[:,cols]=v.transpose(0,2,1).copy().view('<f4')[:,:,0].T
    h=base64.b64decode(a['header'])
    sample=record(s,t,'Native30',h,x,ix,root)
    assert all(a[k]==z for k,z in sample.items())
    return h,x,ix

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pack-native',action='store_true')
    p.add_argument('--record',action='store_true')
    p.add_argument('--export',nargs=4,metavar=('SCENE','TEACHER','ARM','DEST'))
    p.add_argument('--native-only',action='store_true')
    args=p.parse_args()
    if args.pack_native:pack_native()
    if args.native_only:
        with tempfile.TemporaryDirectory() as td:
            b,root=setup_one(SCENES[0],FIELDS[0],td)
            h,x,ix=native(SCENES[0],FIELDS[0],b,root)
            print('Native exact recovery',len(x),plyhash(h,x))
        return
    records=[]
    driver=setup()
    todo=[(s,t)for s in SCENES for t in FIELDS]
    choice=VARIANTS[:-1]
    if args.export:
        assert not args.record
        s,t,arm,dest=args.export
        assert s in SCENES and t in FIELDS and arm in choice+['Native30']
        todo=[(s,t)];choice=[arm]
    if not args.record and 'Native30' not in choice:
        existing={(r['scene'],r['teacher'],r['variant']):r for r in read(D/'fields_sha.csv')}
    for s,t in todo:
        with tempfile.TemporaryDirectory() as td:
            base0,root=setup_one(s,t,td)
            if 'Native30' in choice:
                h,x,ix=native(s,t,base0,root)
                print(export_arrays(s,t,'Native30',dest,h,x,ix,root))
                return
            src=initial(s,t)
            for variant in choice:
                m,origin=field(s,t,variant,src)
                h,x,ix=array(m,origin,base0)
                row=record(s,t,variant,h,x,ix,root)
                if variant=='D19':
                    assert row['ply_sha']==check(s,t)['base']
                assert np.array_equal(base0[1][ix,61:].view('u4'),x[:,61:].view('u4'))
                if not args.record:
                    assert {k:str(v) for k,v in row.items()}==existing[s,t,variant]
                if args.export:print(export_arrays(s,t,variant,dest,h,x,ix,root))
                records.append(row)
                del x,m,origin,h,ix
            print(s,t,len(records),flush=True)
            del src,base0
            gc.collect();torch.cuda.empty_cache()
    if args.record:
        assert len(records)==192
        dump(D/'fields_sha.csv',records)

if __name__=='__main__':main()
