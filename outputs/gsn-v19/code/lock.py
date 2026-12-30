from run import *
import datetime
common='groupspread+bundle+radius+sync+unique+separate'
root=common+'+up+offset+shrink'
base=root+'+bias+confirm'
bias='jbias+jfeature+stopmask+soma'
joint=root+'+jgain+'+bias
methods=dict(**BASELINES,Sync19=base,W19=root+'+bias+jgain',B19=root+'+confirm+'+bias,U19=joint,
             Flat19=joint.replace('+shrink',''),Route19=joint+'+jW',
             Shared19=joint.replace('+soma',''),Bare19=common+'+jgain+neuronbias+jfeature+stopmask',
             Cell19=common+'+jgain+neuronbias+jfeature+stopmask+soma',
             NoMod19=joint.replace('+jfeature+stopmask',''),Neutral19=root+'+jgain+jbias+soma+noSimilarity',
             Gain19=joint+'+current',Hard19=joint+'+hardStop',Input19=joint+'+noInput',
             Q19='groupspread+Wfit+fitbias+confirm+up+bundle+radius+sync+unique')
def lock():
    paths=[*N.glob('code/*.*'),*N.glob('models/*.npz'),*N.glob('metrics/fit/*.json'),*N.glob('train/*.py'),
           *N.glob('train/*.sh'),*N.glob('train/checks/*.json'),*N.glob('logs/dev-*.txt'),
           N/'metrics/sources.csv',N/'metrics/archive.csv',N/'eval/query19.csv',N/'eval/plan19.json',N/'eval/seed19.csv',
           V/'ray/decode12.js',A/'bias/adapter.cjs',X/'code/run16.py',Z/'code/route18.cjs',Z/'code/run18.py',
           Z/'code/data18.py',Z/'metrics/lock.json',*X.glob('compact/spread/*.npz'),*A.glob('bias/models/*.npz'),
           *A.glob('models/*.npz'),*Z.glob('models/*_U16.zst')]
    assert len(list((N/'models').glob('*.npz')))==32 and len(read(N/'metrics/sources.csv'))==480
    hashes={os.path.relpath(path,N):sha(path.read_bytes())for path in sorted(paths)}
    assert hashes['eval/query19.csv']==meta(N/'eval/plan19')['queries_sha']
    now=datetime.datetime.now().astimezone().isoformat()
    data=dict(when=now,primary='U19',methods=methods,geometry={k:'U16' for k in methods},
              supplementary_pairs=[['Sync19','W19'],['Sync19','B19'],['Bare19','Cell19'],['NoMod19','Gain19'],['NoMod19','Neutral19']],
              outcome='Mean foreground IoU of regular 43 by physical re-projection. Paired to U18; report large, small, edges, all 60, other views, new pixel not a new object. Decline release for lack of robust improvement or material regressions.',
              development='L8 (best regular and all 60 development peak IoU in last block, known large-object tradeoff). W19 changes effective gain. Route19 alone additionally changes routing W.',
              sha=hashes)
    with (N/'metrics/lock.json').open('x')as f:json.dump(data,f,indent=1)
if __name__=='__main__':
    if '--test'in sys.argv:
        group('room','dinov3',{'Z'+k:v for k,v in methods.items()},'dev')
        for tag,v in [('U19','L8'),('Sync19','D0'),('Q19','QJ'),('Bare19','L6'),('Cell19','L7')]:
            ids=lambda x:np.load(E/f'dev/out/room_dinov3_{x}.npz')['ids']
            assert np.array_equal(ids('Z'+tag),ids(v)),tag
        print('development comparisons passed')
    else:lock()

