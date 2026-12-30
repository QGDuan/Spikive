"""Freeze all method choices before opening the new points."""
from data18 import *
import datetime
u='groupspread+bias+confirm'
v=u+'+up+bundle'
choices=dict(U16='groupspread',U17=u,B17='groupspread+bias',A18='hard+newbias+spread18',
             W18=u+'+up',O18=u+'+radius',M18='groupspread+confirm+radius+bundle',B18=u+'+radius+bundle',
             C18=u+'+radius+up',F18=v,H18=v+'+half',D18=v+'+twice',S18=v+'+pure',U18=v+'+radius')
if __name__=='__main__':
    dest=Z/'metrics/lock.json';assert not dest.exists()
    assert len(read(Z/'metrics/independence480.csv'))==480
    assert len(read(Z/'metrics/independence32.csv'))==32
    assert not list((Z/'metrics/proof').glob('*.json'))
    files=[]
    for k in ['code/*.py','code/*.cjs','code/*.sh','train/*.sh','train/*.py','train/metrics/*.csv','train/*/*.json',
              'learn/*.py','learn/*.cc','learn/overlap/*.py','learn/overlap/*.cc','learn/overlap/*.csv',
              'learn/*/*.npz','learn/budget/*.py','online/*.py','online/fit/*','online/contrast/*','models/*.zst',
              'metrics/independence*.csv','logs/dev-*.txt','eval/plan18.json','eval/query18.csv','eval/dev18.csv','eval/fresh18_rays.csv','eval/exclude18.csv']:
        files.extend(Z.glob(k))
    files.extend([X/'metrics/lock.json',A/'metrics/lock.json',A/'bias/adapter.cjs',V/'ray/decode12.js',Z/'rgb/scale/lock.json',
                  Z/'rgb/lock.json',*(X/'code'/k for k in ['run16.py','data16.py','archive16.py','origins16.cjs'])])
    for q in (X/'compact/spread',A/'models',A/'bias/models',A/'train/agree',V/'models/scale14',V/'models/time12'):
        files.extend(q.glob('*.npz'));files.extend(q.glob('*.json'))
    lock=dict(when=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),primary='U18',
        methods=choices,geometry={k:'U16'for k in choices},supplementary_pairs=[['B17','A18'],['M18','B18'],['W18','C18'],['O18','C18']],
        basis='Q3 on historical points. Paired development gains on regular large and small IoU in both views and large recall. Compare direct-address bundle to C18 without it. Keep radius multiplier one. No teacher-specific or scene-specific differences.',
        sha={os.path.relpath(p,Z):sha(p.read_bytes())for p in sorted(set(files))if p.is_file()})
    with dest.open('x')as h: json.dump(lock,h,indent=1)
    print('LOCK',lock['when'],sha(dest.read_bytes()),len(lock['sha']),lock['methods'])
