from emit import *
import time
B=D.parent/'spikive-v30/masked'
def controls(s):
 base=V/'work/models'/s
 for i in range(720):
  if (B/f'ready/{s}.json').exists() and (V/f'work/direction/models/end14/{s}_sam2.json').is_file():break
  time.sleep(1)
 f=js(B/f'ready/{s}.json');assert f['feature_sha']==js(D/f'coverage/ready/{s}.json')['feature_sha']
 def graph(kind):
    if kind=='near':return {}
    path=V/'work'/kind if kind!='stride'else D/'stride'
    tm=js(path/f'models/time12/{s}_sam2.json');end=js(path/f'models/end14/{s}_sam2.json')
    assert tm['feature_sha']==end['feature']==f['feature_sha']
    assert tm['adj_sha']==end['adj']==sha((path/f'eval/{s}.adj').read_bytes())
    return dict(file=str(path/f'eval/{s}.adj'),weights=tm['w'],read14=end['sphere'])
 arc=graph('arc');dr=graph('direction')
 case=lambda t:str(B/f'learn/{t}/{s}_sam2.aff')
 versions=dict(Cover=dict(base='coverage'),Dense=dict(base='dense'),ArcOnly=dict(base='coverage',**arc),DenseArc=dict(base='dense',**arc),DenseDir=dict(base='dense',**dr),DenseStride=dict(base='dense',**graph('stride')),DenseRaw=dict(base='dense',file=arc['file']),DenseAssoc=dict(base='dense',**arc,matrix=case('assoc')),DenseContrast=dict(base='dense',**arc,matrix=case('contrast')))
 save(base/'survey.json',versions)
 emit((s,'survey','dev'))
if __name__=='__main__':
 with ProcessPoolExecutor(5)as pool:list(pool.map(controls,sorted(js(V/'metrics/masked/plan.json'),key=lambda s:-js(D/f'coverage/ready/{s}.json')['n'])))

