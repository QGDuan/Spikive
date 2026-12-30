"""Rebuild or check the compact V19 opacity branches without shared scratch files."""
import argparse,sys,tempfile,json
from pathlib import Path
from archive19 import D,load,ARMS,get_meta,sha
sys.path.insert(0,str(D.parents[1]/'gsn-v16/code'))
from archive16 import restore
from data15 import ply
import pack18

def recover(tag,export):
    meta=get_meta(tag)
    sc,t=meta['scene'],meta['teacher']
    assert tag==sc+'_'+t
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        restore(sc,t,tmp)
        vals=load(tag,tmp)
        h,x=ply(tmp/sc/(t+'.ply'))
        y0,d,info=pack18.read_model(sc,t,h,x)
        y=pack18.apply_delta(d,y0,'R18')
        assert pack18.digest(h,y)==meta['r18']
        assert sha(y[:,61:93])==meta['feature']
        result={}
        for k in ([export[1]] if export else ARMS):
            y[:,54]=vals[k][:,0]
            assert sha(y[:,54])==meta['final'][k]
            digest=pack18.digest(h,y)
            if export:
                dest=Path(export[2])
                with dest.open('xb')as f:
                    f.write(h)
                    y.tofile(f)
            result[k]=digest
        print(tag,len(y),result,flush=True)
        return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',nargs=3,metavar=('TAG','ARM','OUTPUT_PLY'))
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    assert not (args.record and args.export)
    tasks=json.loads((D/'lock.json').read_text())['run']
    if args.export:
        name,arm,_=args.export
        assert name in tasks and arm in ARMS
        tasks=[name]
    f=D/'ply_sha.json'
    actual={t:recover(t,args.export)for t in tasks}
    if args.record:
        with f.open('x')as out:
            json.dump(actual,out,indent=2)
    expected=json.loads(f.read_text())
    for t in tasks:
        for key,result in actual[t].items():
            assert result==expected[t][key]
    print('Verified',sum(map(len,actual.values())),'full PLYs')
