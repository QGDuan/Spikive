"""Run after frozen basis fitting. Evaluation-only reader cannot update the teacher or basis."""
from refine8 import *
from table6 import read,write
def main(name):
 basis=np.load(MODELS/f'{name}_projection.npz');method=name+'_refine'
 def loader(m,sc,v):
  assert m==method
  z,size=representation(name,sc,v,basis,True)
  return z,np.array(size)
 grid7.image=loader;grid7.ROOT=ROOT
 grid7.retrieve(method)
def summary():
 data=[]
 for t in TEACHERS[1:]:
  for m in [t+'_full']+([t+'_pc32'] if t in ('dinov3','radio') else [t+'_enc'])+[t+'_refine']:
   f=ROOT if m.endswith('_refine')else data7
   rows=read(f/'retrieval'/f'{m}.csv')
   assert len(rows)==113
   for g in ('all','small','large','B','scan24','scan97','horse','garden'):
    r=[x for x in rows if x['scene']==g]if g.startswith('scan')else [x for x in rows if x['size']!='dtu' and (x['source']=='False')==(g=='B') and (g in ('all','B',x['size'],x['scene']))]
    data.append(dict(method=m,group=g,n=len(r),ap=np.mean([float(x['ap'])for x in r]),width=r[0]['channels'],contrast=np.mean([float(x['pos'])-float(x['neg'])for x in r])))
 write(MET/'ap8.csv',data)
if __name__=='__main__':
 data7=ROOT.parent/'gsn-features'
 torch.set_num_threads(2)
 if sys.argv[1]=='summary':summary()
 else:main(sys.argv[1])
