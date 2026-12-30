"""Frozen source audit. There is no fallback from the new model to any archived prediction."""
from analysis import ARMS,B,R,M,J,hd,read,RENAME,pd,np
import subprocess,sys
def manifest(path,*names):
    subprocess.run(['sha256sum','--quiet','-c',*names],cwd=path,check=True)
def source():
    assert hd(B/'evidence.sha256')=='9a07b462f58365b0a042a826616c743d86da858aa530ad4f77d4ed5c22b4a2c6'
    manifest(B,'evidence.sha256','data.sha256','projection_cache.sha256','seeds/list.sha256')
    manifest(B.parent,'qa/predictions.sha256','qa/decoders.sha256')
    old=pd.read_csv(B/'events.csv')
    z=old[old.arm.isin(RENAME)]
    assert len(z)==465*3 and z[['batch','scene','i','arm']].duplicated().sum()==0
    assert z.groupby(['batch','scene','i']).seed.nunique().eq(1).all()
    assert z.scene.nunique()==28 and z.physical.nunique()==19
    assert hd(B/'examples.json')==hd(J/'examples.json')
    assert R.exists()and M!=R
    print('Historic evidence, archive, aliases and 465 triplets OK')
def sealed():
    f=J.parent/'qa/predictions.sha256'
    expected={((J.parent/'predictions')/b/f'{s}.npz').resolve()for b in ('main','confirm','clock')for s in read(B/f'seeds/{b}.json')}
    found={}
    for line in f.read_text().splitlines():
        sig,path=line.split(None,1)
        p=(J.parent/path.lstrip('*')).resolve()
        if p in expected:
            assert p not in found and hd(p)==sig
            with np.load(p,allow_pickle=False)as t:assert t.files==[ARMS[3]]
            found[p]=sig
    assert set(found)==expected and len(found)==84
    manifest(J.parent,'qa/predictions.sha256')
    print('84 new single-arm packs match the signed list')
if __name__=='__main__':
    source()
    if '--sealed'in sys.argv:sealed()
