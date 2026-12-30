"""Ablate winner-take-all against photon mass conserved across split children.
Candidate-specific files stay separate. The same optical state and network are used."""
from predict34 import *
import predict34 as base
def compile_picker():
 # Return contributing hits from the existing visibility pass, with identical precision and order.
 src=(O/'gsn-v18/robot/picker.cpp').read_text()
 src=src.replace('napi_value result;require(napi_create_array_with_length(e,10,&result));','napi_value result;require(napi_create_array_with_length(e,10+2*a.used,&result));')
 loc=src.index('    return result;',src.index('static napi_value cast('))
 src=src[:loc]+"""    double visibility=1;
    for(unsigned i=0;i<a.used;++i){
        const auto& hit=static_cast<Tree*>(p)->hits[i];
        napi_value v,w;
        require(napi_create_double(e,double(hit.id),&v));
        require(napi_create_double(e,double(float(hit.alpha*visibility)),&w));
        require(napi_set_element(e,result,10+2*i,v));
        require(napi_set_element(e,result,11+2*i,w));
        visibility*=1-hit.alpha;
    }
"""+src[loc:]
 cpp=H/'code/photons.cpp';cpp.write_text(src)
 subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared','-DNAPI_VERSION=8','-I/usr/include/node',cpp,'-o',H/'work/photons.node'],check=True)
 js=(V/'judge/pick.cjs').read_text().replace("path.join(o,'gsn-v18/robot/picker.node')","path.join(__dirname,'../work/photons.node')")
 (H/'code/photons.cjs').write_text(js)
orig=base.take
def take(s,folder):
 if folder.parent.name=='current':return orig(s,folder)
 root=H/'qa/surface/clicks'/s/'done.json'
 standard=c.load(root)['new']
 pp=np.fromfile(folder/'parent.i32','<i4')
 records={}
 for k,g in standard.items():
  rays=json.loads(subprocess.check_output(['node',H/'code/photons.cjs',folder,s,k],input=json.dumps(g['points']).encode()))
  hits=[];trace=[]
  for x,ref in zip(rays['result'],g['hits']):
   assert x[0]==ref and len(x)==10+2*x[7]
   if ref<0:hits.append(-1);trace.append([]);continue
   weights={};peak={}
   for j,w in zip(x[10::2],x[11::2]):
    h=int(pp[j])
    weights[h]=weights.get(h,0)+w
    if h not in peak or w>peak[h][1]:peak[h]=(j,w)
   assert abs(max(v[1]for v in peak.values())-x[1])<1e-6
   winner=max(weights,key=weights.get)
   hits.append(peak[winner][0])
   trace.append(dict(top=ref,chosen=peak[winner][0],family=winner,weight=weights[winner],single=x[1],support=len(weights)))
  records[k]=dict(points=g['points'],hits=hits,times=rays['ms'],trace=trace)
 return records
if __name__=='__main__':
 compile_picker()
 base.take=take
 r=session.Runtime();todo=(H/'code/targets.txt').read_text().split()
 while todo:
  for s in todo.copy():
   if not (H/'qa/surface/clicks'/('d_'+s)/'done.json').is_file():continue
   f=T/'family'/s;f.parent.mkdir(exist_ok=True,parents=True)
   if not f.exists():f.symlink_to(T/'surface'/s,target_is_directory=True)
   base.freeze('d_'+s,'family',r);todo.remove(s)
  if todo:time.sleep(6)
 r.close()
