"""Generate a compact, non-oracle presentation with independent study scopes."""
from audit5 import *
from page5 import clean,stats,pack,MASKROOT
from score_diagnostics import factorize
def subset(d,g):return [v for v in d.values()if g in groups(v)]
def summary(partial):
    focus=[];detail=[];gain=[];factors=[];times=[];checks=[];spill=[]
    for sc in ('horse','garden'):
        data=defaultdict(dict)
        append(data,'v4',read(OLD/f'metrics/results_guided_{sc}.csv'),['guarded'])
        append(data,'v5',read(M/f'aligned_{sc}.csv'),['aligned_scale'])
        for arm in ('key','geo','mass','input','clean'):
            if not (M/f'relative_{arm}_{sc}.csv').is_file():
                if partial:continue
                raise FileNotFoundError(arm+'/'+sc)
            append(data,arm,read(M/f'eval_{arm}_{sc}.csv'),['joint'])
            append(data,arm,read(M/f'relative_{arm}_{sc}.csv'))
            if arm=='clean'and (M/f'aligned_clean_{sc}.csv').is_file():
                append(data,arm,read(M/f'aligned_clean_{sc}.csv'),['aligned_scale'])
                m=json.loads((OUT/f'models/training_clean_{sc}.json').read_text())
                k=json.loads((OUT/f'models/training_input_{sc}.json').read_text())
                q=json.loads((OUT/f'models/aligned_clean_{sc}.json').read_text())
                assert q['exact_features']and q['exact_geometry'] and m['online']['exact_inheritance']
                assert m['view_digest']==k['view_digest'] and m['online']['n']==q['n'] and q['training']==60
                assert digest(OUT/f'models/aligned_clean_{sc}.bin')==q['model_sha256']
                assert digest(OUT/f'models/clean_{sc}.bin')==m['online']['sha256']
                assert digest(OUT/f'prepared/{sc}/points3d_with_features.ply')==m['init_sha256']
            elif arm=='clean' and not partial:raise ValueError('missing final calibration')
        n0,n1=checkrows(data)
        assert (n0,n1)==(75,45)
        if not partial:assert len(data)==13
        for method,ds in data.items():
            first=next(iter(ds.values()))
            arm=method.split('.')[0]
            p=OLD/f'metrics/results_guided_{sc}.csv' if arm=='v4'else M/f'eval_{arm}_{sc}.csv'
            rr=next(r for r in read(p)if r['direction']=='A'and r['source']=='True')
            for g in ('all','small','large','five','B','B_five','reverse','reverse_five'):
                zs=subset(ds,g)
                if not zs:continue
                focus.append(dict(scene=sc,config=method,group=g,n=len(zs),gs=int(rr['n_gs']),psnr=float(rr['psnr']),**desc(zs)))
        for q,r in data['v4.guarded'].items():
            if r['direction']=='A'and r['click']=='0':
                detail.append(dict(scene=sc,idx=r['idx'],name=r['name'],src=r['src'],view=r['view'],source=r['source'],
                     x=r['x'],y=r['y'],**{k:float(d[q]['iou'])for k,d in data.items()}))
        for a,b in [('key.joint','input.joint'),('v4.guarded','input.relative'),('v4.guarded','clean.aligned_scale'),
                   ('v5.aligned_scale','clean.aligned_scale'),('input.relative','clean.relative')]:
            if b not in data:continue
            for g in ('all','small','large','five','B','B_five','reverse'):
                qs=[q for q,z in data[a].items() if g in groups(z)]
                if not qs:continue
                impact=[factorize(data[a][q],data[b][q])for q in qs]
                gain.append(dict(scene=sc,**pair(g,a,b,qs,data),**{k:np.mean([z[k]for z in impact])for k in impact[0]}))
        if 'mass.joint'in data:
            for g in ('all','small','large','five','B','B_five','reverse'):
                for field in ('iou','coverage','norm_iou'):
                    values=[]
                    for a in ['key','geo','mass','input']:
                        z=subset(data[a+'.joint'],g);values.append(float(np.mean([float(r[field])for r in z])))
                    x,U,V,R=values
                    factors.append(dict(scene=sc,group=g,metric=field,key=x,geo=U,mass=V,input=R,
                       geometric_effect=.5*(U-x+R-V),mass_effect=.5*(V-x+R-U),interaction=R-U-V+x))
    if not partial:
        output('final_cases',detail);output('factorial5',factors)
    output('final_focus',focus);output('final_change',gain)
    result=dict(events=json.loads((M/'events5.json').read_text()),summary=stats('summary5'),focus=[clean(x)for x in focus],
            changes=[clean(x)for x in gain],held=stats('holdout5_summary'),timing=stats('timing5'),threads=stats('scalebatch_aggregate'),
            probes=stats('episodes5_aggregate'),support=stats('geometry5'),activation=stats('activation5'))
    result.update(sensitivity=stats('global5_summary'),shared=stats('shared5_summary'))
    result['demo']=[]
    for z in read(M/'aligned_scan97.csv'):
        if z['method']!='aligned_scale':continue
        f=MASKROOT/f"aligned_masks/v5/scan97_0_{z['view']}.npz"
        with np.load(f)as a:plane=a['aligned_scale'].astype('u1')
        assert plane.sum()==int(z['px'])
        result['demo'].append(dict(view=int(z['view']),iou=float(z['iou']),mask=pack(plane),w=plane.shape[1],h=plane.shape[0]))
    assert len(result['demo'])==4
    (OUT/'overview.js').write_text('window.GSN='+json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';')
    for s in focus:
        if s['group']=='all':print(s['scene'],s['config'],round(100*s['iou'],2))
if __name__=='__main__':summary('--partial'in sys.argv)
