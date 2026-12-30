"""Validate exported masks, fold isolation, learned scores and paired camera IDs."""
from study import *
def verify():
    tab=rows(m/'final.csv');G=json.loads((m/'gates.json').read_text());sizes=json.loads((lab/'tokens/manifest.json').read_text())
    assert len(tab)==1925
    for t in tab:
        top='near' if t['method'].startswith('near') else 'pulse'
        model=G[top]['room' if t['scene']=='lounge' else t['scene']]
        group=lambda z:'room' if z['scene']=='lounge' else z['scene']
        assert model['train']==sum(1 for a in tab if a['method']==top and a['direction']=='A' and group(a)!=group(t))
        n=sizes[t['scene']]['n']
        l,g,c,k,u=map(float,[t[z] for z in ['local','global_n','inside','views','mean']])
        x=[np.log((l+1)/n),np.log((g+1)/n),l==1,c/max(l,1),c/max(1,g),k/15,u,abs(np.log((g+1)/(l+1)))]
        z=np.dot(model['W'],x)+model['B']
        assert abs(1/(1+np.exp(-z))-float(t['prob']))<1e-7
        if t['direction']!='A' or t['click']!='0':continue
        root=lab/'plots'/t['scene'];oldf=old/'figures'/t['scene']
        for suffix,metric in [('','iou'),('b','cross')]:
            if not t[metric]:continue
            im=cv2.imread(str(root/(suffix+t['idx']+'_'+t['method']+'.png')),0)>0
            gt=cv2.imread(str(oldf/(suffix+t['idx']+'_ref.png')),0)>0
            assert abs(float((im & gt).sum())/float((im | gt).sum())-float(t[metric]))<1e-7
    print('Masks, camera pairing and held-out weights verified.',len(tab))
    check=rows(m/'final_dtu.csv')
    keys={(t['scene'],t['idx'],t['method']) for t in check}
    for v in keys:assert len({r['hash'] for r in check if (r['scene'],r['idx'],r['method'])==v})==1
    print('Stable multi-camera selection hashes',len(keys))
    other=[]
    for name in ['final_unseen','final_reverse']:
        q=rows(m/(name+'.csv'))
        assert len(q)==1140
        for k in ['all']+list(dict.fromkeys(t['scene'] for t in q)):
            subset=[t for t in q if k in ['all',t['scene']]]
            for method,x in pair(subset).items():
                other.append(dict(direction='B to A' if name.endswith('reverse') else 'A to B',scene=k,method=method,**x))
    write(m/'transfer-summary.csv',other)
    for case in ['small','large','all']:
        for data,method in [('benchmark.csv','pulse_gate'),('out_of_fold.csv','learned'),('final.csv','pulse_gate')]:
            subset=[t for t in rows(m/data) if case in ('all',t['size']) and t['method']==method and t.get('direction','A')=='A']
            print(case,data,len(subset),*[round(avg(a,'iou'),4) for a in [[t for t in subset if t['click']=='0'],subset]])
if __name__=='__main__':verify()
