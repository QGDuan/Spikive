"""Auditable point membership identities. No target image/annotation used."""
from run import *
import csv,gzip
def summary(sc,t,mode):
 stem=sc+'_'+t+'_'+mode
 if (Z/'checks'/(stem+'_paths.csv.gz')).exists():return True
 paths=[Z/'checks'/(stem+k+'.json')for k in ('','pn')]
 if not all(f.is_file() for f in paths):return False
 sig=json.loads(paths[0].read_text());sig2=json.loads(paths[1].read_text())
 assert sig['input']==sig2['input']
 n=sig['proof']['n']
 assert n==sig2['proof']['n']
 variants={**sig['variants'],**sig2['variants']}
 data={}
 for k in ('','r','p','b','m','c','n'):
  file=OUT/(stem+k+'.npz')
  assert sha(file.read_bytes())==variants[k]['file']
  with np.load(file)as z:
   data[k]={attr:z[attr] for attr in z.files}
  assert sha(data[k]['ids'])==variants[k]['ids']
  assert np.array_equal(data[k]['seeds'],data['']['seeds'])
  assert data[k]['offsets'][-1]==len(data[k]['ids'])
 def ids(k,i):
  raw=data[k];start,end=raw['offsets'][i:i+2]
  return raw['ids'][start:end]
 rows=[];buf=np.zeros(n,'u1')
 for i,seed in enumerate(data['']['seeds']):
  buf.fill(0)
  bits=['','b','p','r','c','m','n']
  counts={}
  for j,k in enumerate(bits):
   a=ids(k,i)
   assert (seed>=0 and len(a)>0 and seed==a[0]) or (seed<0 and len(a)==0)
   buf[a]|=1<<j
   counts[k]=len(a)
  freq=np.bincount(buf,minlength=128)
  mask=np.arange(len(freq))
  def cnt(r):return int(freq[r].sum())
  full,core,reachable,base,flat,same,local=[(mask&(1<<j))>0 for j in range(7)]
  for k,mask0 in zip(bits,[full,core,reachable,base,flat,same,local]):assert counts[k]==cnt(mask0)
  assert not cnt(core&~full)
  promoted=[a['j'] for a in sig2.get('rounding',[]) if a['q']==i]
  assert cnt(reachable&~base)==len(promoted) and all(reachable[buf[j]] and not base[buf[j]] for j in promoted)
  assert np.array_equal(ids('',i)[:counts['b']],ids('b',i))
  event={k:int(data[''][k][i]) for k in ['same','cross','terminal','terminalStop','terminalWait','stop','wait','touched','invalid','blocked','waves','events']}
  assert counts[''] == (1 if seed>=0 else 0)+event['same']+event['cross']+event['terminal']
  assert counts['']-counts['b']==event['terminal']==event['terminalStop']+event['terminalWait']
  assert event['stop']+event['wait']+event['same']+event['cross']+event['terminal']==event['touched']
  assert event['stop']+event['invalid']==event['blocked']
  assert not data['m']['cross'][i] and not data['p']['cross'][i] and not data['p']['terminal'][i]
  row=dict(scene=sc,teacher=t,q=i,version=mode,seed=seed,total=n,selected=counts[''],eligible=counts['r'],reachable=counts['p'],core=counts['b'],**event)
  row.update(rounded_up=len(promoted),unreachable=cnt(base&~reachable),rescued=cnt(core&~reachable),vetoed=cnt(reachable&~core),
             core_ineligible=cnt(core&~base),terminal_ineligible=cnt(full&~core&~base),
             terminal_reachable=cnt(full&~core&reachable),core_reconnected=cnt(core&base&~reachable),
             recurrent_added=cnt(full&~local),recurrent_removed=cnt(local&~full),
             memory_added=cnt(full&~same),memory_removed=cnt(same&~full),
             timing_added=cnt(full&~flat),timing_removed=cnt(flat&~full))
  assert row['eligible']+row['rounded_up']-row['unreachable']+row['rescued']-row['vetoed']+row['terminal']==row['selected']
  rows.append(row)
 dst=Z/'checks'/(stem+'_paths.csv.gz')
 with gzip.open(dst.with_suffix('.tmp'),'wt')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 dst.with_suffix('.tmp').replace(dst)
 print(stem,len(rows),sum(r['selected']for r in rows))
 return True
if __name__=='__main__':
 jobs=[(s,t,v)for v in ['U14','U15']for s in 'scan97 scan24 room bonsai lounge horse garden truck'.split()for t in 'sam1 sam2 dinov3 radio'.split()]
 while jobs:
  jobs=[j for j in jobs if not summary(*j)]
  if jobs:time.sleep(10)
 print('All path invariants passed')
