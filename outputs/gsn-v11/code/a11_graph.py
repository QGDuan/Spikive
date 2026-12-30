"""Within-SAM1 graph, window, dictionary, SH sensitivity with the same V9 stopping network.
No new fitted parameters or score-dependent method route.
"""
from a11_causal import *
from itertools import product
scratch=TMP/'factor'
scratch.mkdir(exist_ok=True)
def graph_fields(z):
 return z.f.row,z.f.edges,z.p.remote
def compare(sc):
 a,m=native(sc);f=np.ascontiguousarray(a[:,61:93]);del a
 hold=head9(sc);k=B.j.Decoder(sc,training=True,threads=1)
 assert C.restore(sc,'sam1')=='local'
 z=C.load(sc,'sam1','local')
 n=z.n
 assert k.n==n and np.array_equal(k.surface,z.surface)
 old,new=graph_fields(k),graph_fields(z)
 g,all_sh,relay=C.variants(sc,z,amplitude=False)
 sh=(g[2:n+3],g[n+3:],relay)
 assert np.array_equal((sh[2][n+3:]>>12),(new[2][n+3:]>>12))
 mixed=(new[0],new[1],relay)
 tags={};arrays={}
 bits=k.p.model.copy(),z.p.model.copy()
 win=np.bincount(bits[0][0],minlength=4)
 meta=dict(scene=sc,n=n,old0=win[0],old1=win[1],old3=win[3],new1=int((bits[1][0]==1).sum()),
   confidence_diff=int((k.f.c!=z.f.c).sum()),winners_diff=int((k.f.winner!=z.f.winner).sum()),
   cand_old=len(k.f.quality),cand_new=len(z.f.quality),old_edges=len(old[2])-n-3,new_edges=len(new[2])-n-3,
   old_local=len(old[1]),new_local=len(new[1]),sh_weight_diff=int(np.count_nonzero(sh[2]!=new[2])),
   saturation_diff=int(np.count_nonzero(((sh[2][n+3:]&4095)==4095)!=((new[2][n+3:]&4095)==4095))))
 with np.load(TMP/(sc+'.npz'))as z1:
  seeds=z1['Graph_s'];baseline=z1['F9_seq'];treated=z1['Graph_seq']
 for j,decoder in enumerate((k,z)):
  decoder.prompts=None;decoder.params['joint']=hold;B.data.rebind(decoder,f)
  for u,GX in enumerate((old,new,sh)):
   decoder.f.row,decoder.f.edges,decoder.p.remote=GX
   decoder.prompts=C.fast8.Anchor(decoder,C.neutral(),True)
   for tw in range(2):
    decoder.p.model[:]=bits[tw]
    C.evidence.bind(decoder)
    seq=[decoder.clicks([int(i)],'joint',1,mode=13)[0]for i in seeds]
    assert decoder.prompts.retries==0
    k0='d%dg%dt%d'%(j,u,tw)
    ids=np.concatenate(seq)
    if k0=='d0g0t0':assert np.array_equal(ids,baseline)
    if k0=='d1g2t1':assert np.array_equal(ids,treated)
    arrays[k0+'_seq']=ids;arrays[k0+'_ix']=np.r_[0,np.cumsum(list(map(len,seq)))];arrays[k0+'_s']=seeds
    tags[k0]=dict(method=k0,scene=sc,result=sha(ids),seeds=sha(seeds),dictionary=sha(decoder.p.buf),
                  graph=sha(decoder.p.remote),window=sha(decoder.p.model[0]),feature=sha(f),stop=sha(hold))
    print(sc,k0,len(ids),flush=True)
  decoder.prompts=None
 np.savez(scratch/(sc+'.npz'),**arrays)
 (scratch/(sc+'.json')).write_text(json.dumps(list(tags.values())))
 (scratch/(sc+'.meta')).write_text(json.dumps(meta,default=int))
if __name__=='__main__':
 if sys.argv[1]=='predict':
  for sc in sys.argv[2:]or v.SC:
   if not (scratch/(sc+'.meta')).is_file():compare(sc);gc.collect()
 elif sys.argv[1]=='measure':
  import a11_causal
  a11_causal.TMP=scratch
  S=ev._runtime()
  torch.cuda.set_per_process_memory_fraction(1900*2**20/torch.cuda.get_device_properties(0).total_memory)
  rows=[];meta=[];graph=[]
  with torch.no_grad():
   for sc in sys.argv[2:]or v.SC:
    rs,files=measure(sc,S);rows+=rs;meta+=files
    graph.append(json.loads((scratch/(sc+'.meta')).read_text()))
    gc.collect();torch.cuda.empty_cache()
  print('allocated / reserved MiB',torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
  if not sys.argv[2:]:
   assert len(rows)==761*12
   audit.save_csv(dest/'a11_factor_views.csv',rows)
   audit.save_csv(dest/'a11_factor_check.csv',meta)
   audit.save_csv(dest/'a11_factor_meta.csv',graph)
