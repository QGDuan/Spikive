"""Check the distribution from a directory with no source checkout on the path."""
import tempfile,sys,os,subprocess,zipfile,hashlib
from stage5 import OUT,TMP
tests=[['horse','--view','68','--xy','517','286','--xy','335','276'],
       ['garden','--arm','input','--view','31','--xy','251','156']]
if '--full'in sys.argv:tests.append(['garden','--arm','clean','--view','31','--xy','251','156'])
if '--full' in sys.argv:tests.append(['scan97','--uniform','--view','23','--xy','498','376'])
if '--full'in sys.argv:
    tests.extend([['room','--arm',a,'--view','12','--xy','635','574'] for a in ('relief','retain')])
with tempfile.TemporaryDirectory(dir=TMP) as t:
    root=type(TMP)(t)
    with zipfile.ZipFile(OUT/'GSN5-CPU-SDK.zip')as z:
        assert z.testzip()is None
        z.extractall(root)
    env=dict(os.environ)
    env.pop('GSN5_TMP',None);env.pop('PYTHONPATH',None)
    env['TMPDIR']=t
    env['PYTHONDONTWRITEBYTECODE']='1'
    for i,case in enumerate(tests):
        arm=case[2] if '--arm' in case else 'uniform' if '--uniform' in case else 'v5'
        relative=f'checkpoints/{arm}/{case[0]}.zip'
        path=root/relative
        path.parent.mkdir(exist_ok=True,parents=True)
        path.symlink_to(OUT/relative)
        out=root/f'test{i}'
        subprocess.run([sys.executable,'code/click5.py',*case,'--threads','4','--dir',str(out)],cwd=root,env=env,check=True)
        assert len(list(out.glob('*.ply')))==case.count('--xy')
        for f in out.glob('*.ply'):
            if arm in ('uniform','relief','retain'):
                import numpy as np
                assert np.load(f.with_suffix('.npy')).size==dict(uniform=8925,relief=2289,retain=2230)[arm]
            elif arm!='clean':
                expected=OUT/'examples'/f.name
                assert f.read_bytes()==expected.read_bytes()
                assert f.with_suffix('.npy').read_bytes()==expected.with_suffix('.npy').read_bytes()
            print('verified',arm,case[0],f.name,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
    subprocess.run([sys.executable,'code/serve5.py','--help'],cwd=root,env=env,check=True,stdout=subprocess.DEVNULL)
