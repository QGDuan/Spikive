"""Check byte-exact archive members and run a clean CPU export without the research PYTHONPATH."""
from pathlib import Path
import subprocess,sys,zipfile,tempfile,os,hashlib,csv
B=Path(__file__).resolve().parents[1]
def main():
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='gsn5-sdk-')as d,zipfile.ZipFile(B/'GSN5-CPU-8.zip')as z:
        dst=Path(d)
        z.extractall(d)
        with (B/'metrics/archives5.csv').open(encoding='utf-8-sig')as f:
            wanted=[r for r in csv.DictReader(f)if r['arm']in ('v5','uniform','relief')]
        assert len(wanted)==19
        for r in wanted:
            x=dst/'checkpoints'/r['arm']/(r['scene']+'.zip')
            assert hashlib.sha256(x.read_bytes()).hexdigest()==r['sha256']
        env={k:v for k,v in os.environ.items()if k in ('HOME','LANG','PATH','LD_LIBRARY_PATH')}
        env['GSN5_TMP']=d+'/work';env['OMP_WAIT_POLICY']='PASSIVE';env['OPENBLAS_NUM_THREADS']='1'
        args=[sys.executable,'code/click5.py','scan97','--arm','relief','--view','23','--xy','498','376','--threads','4','--dir','export']
        subprocess.run(args,env=env,cwd=dst,check=True)
        data=next((dst/'export').glob('*.ply')).read_bytes()
        h,body=data.split(b'end_header\n',1)
        assert b'element vertex 8583' in h and len(body)==8583*440
        print('19 archived models OK. scan97 CPU export:',len(body)//440,hashlib.sha256(data).hexdigest())
if __name__=='__main__':main()
