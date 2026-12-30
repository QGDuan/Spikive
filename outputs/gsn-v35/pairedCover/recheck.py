"""Cross-check the candidate's original independent decoder with the release-side loader for both variants."""
from inputs import *
worker=V/'ray/worker29.js';decoder=HERE.parent/'judge/decode35.cjs'
lines=[]
for s in names:
 f=selected(s);i=f['queries'];assert f==read(HERE.parent/f'paired/inputs/{s}.json')
 qa=read(HERE.parent/f'paired/independent/{s}.json');d=read(HERE/f'direct/{s}.json');u=read(HERE/f'independent/{s}.json')
 assert d['reader_sha']==hd(decoder)and d['same_as_independent']==len(i)
 assert qa['source_input']==d['source_input']==u['source_input']
 assert all(a['order']==b['order']and a['members']==b['members']for a,b in zip(u['events'],d['events']))
 os.environ['GSN35_FIT']=str(S/'fit')
 x=node(decoder,'d_'+s,input=[a['hit']for a in i if a['hit']>=0])
 assert len(x['results'])==sum(a['hit']>=0 for a in i)
 prediction=iter(x['results'])
 for inp,b,a in zip(i,qa['events'],d['events']):
  seed=inp['hit'];assert seed==b['hit']==a['hit']and b['q']==a['q']==inp['q']
  ids=np.empty(0,'<u4')if seed<0 else np.array(next(prediction)['ids'],'<u4')
  bits=np.zeros(f['n'],'u1');bits[ids]=1
  assert sha(ids)==b['order']and sha(np.packbits(bits))==b['members']
  lines.append(dict(scene=s,q=b['q'],seed=seed,fit_n=b['selected'],coverage_n=a['selected'],fit_member=b['members'],cover_member=a['members'],fit_hash_verified=True,coverage_hash_verified=True))
 print('PASSED',s,len(i),flush=True)
assert len(lines)==59 and sum(row['seed']<0 for row in lines)==1
writecsv(MET/'decoder_consistency.csv',lines)
save(MET/'decoder_audit.json',dict(worker_sha=hd(worker),decoder_sha=hd(decoder),consistent_pairs=len(lines),hits=sum(row['seed']>=0 for row in lines),miss=sum(row['seed']<0 for row in lines),proof=hd(MET/'decoder_consistency.csv')))
